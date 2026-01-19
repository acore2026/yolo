# core/runtime/runner.py
from __future__ import annotations
import asyncio
import time
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, Tuple

def now_ms() -> int:
    return int(time.time() * 1000)

@dataclass
class FramePacket:
    pts: int
    ts_sender_ms: int
    frame: Any              # av.VideoFrame or numpy or whatever
    ts_recv_ms: int         # B-side receive timestamp (approx)
    is_keyframe: bool = False  # 是否关键帧（用于抽帧）
    propagated_from: Optional[int] = None  # 如果是从其他帧传播的，记录源PTS
    # original_frame: Optional[Any] = None  # 原始帧（如果resize了，保存原始帧用于回传）
    # original_size: Optional[Tuple[int, int]] = None  # 原始尺寸 (width, height)
    # resize_scale: Optional[float] = None  # resize时的缩放比例
    # resize_pad: Optional[Tuple[float, float]] = None  # resize时的填充偏移 (pad_w, pad_h)

@dataclass
class InferOutput:
    pts: int
    ts_sender_ms: int
    ts_infer_ms: int
    infer_ms: int
    dets: list

class TokenBucket:
    """
    Token bucket rate limiter.

    - rate: tokens per second (max_infer_fps)
    - capacity: max tokens to accumulate (burst control). Default 1.0 means no burst.
    """
    def __init__(self, *, rate: float, capacity: float = 1.0):
        self.rate = max(0.0, float(rate))
        self.capacity = max(0.0, float(capacity))
        self.tokens = self.capacity
        self.last_t = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        dt = now - self.last_t
        self.last_t = now
        if self.rate <= 0.0 or self.capacity <= 0.0:
            self.tokens = self.capacity
            return
        self.tokens = min(self.capacity, self.tokens + dt * self.rate)

    def can_take(self, n: float = 1.0) -> bool:
        self._refill()
        return self.tokens >= n

    def take(self, n: float = 1.0) -> bool:
        self._refill()
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False

    def time_to_next(self, n: float = 1.0) -> float:
        """
        Seconds until at least n tokens are available.
        """
        self._refill()
        if self.tokens >= n:
            return 0.0
        if self.rate <= 0.0:
            return 0.0
        return (n - self.tokens) / self.rate


class LatestFrameRunner:
    """
    Real-time runner with buffer queue + token-bucket infer_fps throttle.
    Supports dynamic batch inference when frames are backlogged.

    Key improvements:
    - Uses a buffer queue instead of latest-frame-wins to prevent frame loss
    - Receiving and processing are decoupled: frames are buffered and processed in order
    - When backlogged, switches to batch mode for better GPU utilization.
    """
    def __init__(
        self,
        *,
        logger: logging.Logger,
        max_infer_fps: float = 10.0,
        infer_fn: Callable[[FramePacket], Awaitable[InferOutput]],
        burst: float = 1.0,  # <=1 means essentially no burst; set >1 to allow short bursts
        # Buffer configuration
        buffer_size: int = 100,  # Buffer队列大小，用于解耦接收和处理
        # Batch inference parameters
        enable_batch: bool = True,
        batch_threshold: int = 3,  # 触发batch的待处理帧数
        max_batch_size: int = 8,  # 最大batch大小
        min_batch_size: int = 2,  # 最小batch大小
        single_threshold: int = 1,  # 恢复single模式的阈值
        batch_timeout_ms: int = 50,  # batch收集超时（毫秒）
        drop_ratio_threshold: float = 0.1,  # 丢帧率阈值
        infer_ms_threshold: int = 200,  # 单帧推理时延阈值（毫秒）
    ):
        self.logger = logger
        self.max_infer_fps = float(max_infer_fps)
        self.infer_fn = infer_fn

        # Buffer queue: 解耦接收和处理，避免帧丢失
        self.buffer_size = max(10, buffer_size)  # 最小10帧
        self._frame_queue: asyncio.Queue[FramePacket] = asyncio.Queue(maxsize=self.buffer_size)
        self._new_event = asyncio.Event()
        self._lock = asyncio.Lock()

        # Batch inference support
        self.enable_batch = enable_batch
        self.batch_threshold = batch_threshold
        self.max_batch_size = max_batch_size
        self.min_batch_size = min_batch_size
        self.single_threshold = single_threshold
        self.batch_timeout_ms = batch_timeout_ms
        self.drop_ratio_threshold = drop_ratio_threshold
        self.infer_ms_threshold = infer_ms_threshold
        
        # Batch mode state
        self._batch_mode = False
        self._pending_queue: list[FramePacket] = []  # 积压队列（batch模式使用）
        self._batch_collect_start: Optional[float] = None  # batch收集开始时间

        # metrics
        self.total_processed = 0
        self.total_dropped = 0
        self.pushed = 0
        self.processed = 0
        self.dropped = 0
        self.buffer_overflow = 0  # Buffer溢出次数
        self.last_infer_ms = 0
        self.last_pts: Optional[int] = None
        
        # Batch metrics
        self.batch_count = 0
        self.batch_processed = 0
        
        # 推理时延统计
        from core.metrics.sliding_window import SlidingWindow
        self.infer_ms_win = SlidingWindow(maxlen=200)

        # token bucket
        # capacity=burst tokens; typical: 1.0 for strict rate, 2-3 for small burst tolerance
        self._tb = TokenBucket(rate=self.max_infer_fps, capacity=float(burst))

        self._stop = False

    async def push(self, pkt: FramePacket) -> None:
        """
        Add frame to buffer queue. If buffer is full, drop the oldest frame.
        In batch mode, also add to pending queue for batch collection.
        """
        async with self._lock:
            self.pushed += 1
            self.last_pts = pkt.pts
            
            # 尝试加入buffer队列
            try:
                self._frame_queue.put_nowait(pkt)
            except asyncio.QueueFull:
                # Buffer满，丢弃最旧的帧
                try:
                    dropped_pkt = self._frame_queue.get_nowait()
                    self.dropped += 1
                    self.total_dropped += 1
                    self.buffer_overflow += 1
                    # 加入新帧
                    self._frame_queue.put_nowait(pkt)
                except asyncio.QueueEmpty:
                    # 理论上不应该发生，但防御性处理
                    pass
            
            # Batch模式：同时加入pending_queue用于batch收集
            if self._batch_mode:
                self._pending_queue.append(pkt)
                # 限制pending_queue大小，避免内存泄漏
                if len(self._pending_queue) > self.max_batch_size * 2:
                    # 保留最新的，丢弃最旧的
                    dropped_count = len(self._pending_queue) - self.max_batch_size
                    self._pending_queue = self._pending_queue[-self.max_batch_size:]
                    # 注意：这里不增加dropped计数，因为已经在buffer中处理过了
            
            self._new_event.set()

    async def pop_latest(self) -> Optional[FramePacket]:
        """
        Pop a frame from buffer queue (FIFO).
        In batch mode, return None (batch will be collected separately).
        """
        if self._batch_mode:
            # Batch mode: return None (batch will be collected separately)
            return None
        else:
            # Single mode: pop from buffer queue (FIFO)
            try:
                pkt = self._frame_queue.get_nowait()
                # 如果队列为空，清除事件；否则保持set状态
                if self._frame_queue.empty():
                    self._new_event.clear()
                return pkt
            except asyncio.QueueEmpty:
                self._new_event.clear()
                return None
    
    def _should_use_batch(self) -> bool:
        """判断是否应该使用batch模式"""
        if not self.enable_batch:
            return False
        
        # 计算待处理帧数（buffer队列 + pending队列）
        buffer_count = self._frame_queue.qsize()
        pending_count = len(self._pending_queue)
        total_pending = buffer_count + pending_count
        
        # 计算丢帧率
        drop_ratio = self.dropped / max(1, self.pushed)
        
        # 计算平均推理时延
        avg_infer_ms = self.infer_ms_win.p50() if len(self.infer_ms_win) > 0 else 0
        
        # 触发条件
        should_batch = (
            total_pending >= self.batch_threshold or
            drop_ratio > self.drop_ratio_threshold or
            avg_infer_ms > self.infer_ms_threshold
        )
        
        return should_batch
    
    def _should_use_single(self) -> bool:
        """判断是否应该切换回single模式"""
        # 计算待处理帧数（buffer队列 + pending队列）
        buffer_count = self._frame_queue.qsize()
        pending_count = len(self._pending_queue)
        total_pending = buffer_count + pending_count
        
        # 计算平均推理时延
        avg_infer_ms = self.infer_ms_win.p50() if len(self.infer_ms_win) > 0 else 0
        
        # 退出条件：积压消除且推理时延正常
        should_single = (
            total_pending <= self.single_threshold and
            avg_infer_ms < self.infer_ms_threshold * 0.5  # 使用更严格的阈值避免抖动
        )
        
        return should_single
    
    async def _collect_batch(self) -> list[FramePacket]:
        """收集batch，返回待处理的帧列表"""
        batch: list[FramePacket] = []
        
        # 从buffer队列中收集帧
        while len(batch) < self.max_batch_size:
            try:
                pkt = self._frame_queue.get_nowait()
                batch.append(pkt)
            except asyncio.QueueEmpty:
                break
        
        # 如果batch太小，等待更多帧（但不超过timeout）
        if len(batch) < self.min_batch_size and len(batch) > 0:
            self._batch_collect_start = time.time()
            # 等待更多帧到达（但检查是否已停止）
            wait_time = self.batch_timeout_ms / 1000.0
            elapsed = 0.0
            check_interval = 0.01  # 每10ms检查一次
            
            while elapsed < wait_time and not self._stop:
                await asyncio.sleep(min(check_interval, wait_time - elapsed))
                elapsed += check_interval
                
                # 尝试从队列收集更多帧
                try:
                    pkt = self._frame_queue.get_nowait()
                    batch.append(pkt)
                    if len(batch) >= self.max_batch_size:
                        break
                except asyncio.QueueEmpty:
                    continue
            
            # 再次从buffer队列收集（如果还没停止）
            if not self._stop:
                while len(batch) < self.max_batch_size:
                    try:
                        pkt = self._frame_queue.get_nowait()
                        batch.append(pkt)
                    except asyncio.QueueEmpty:
                        break
        
        # 如果batch为空且已停止，这是正常的（不需要警告）
        if len(batch) == 0:
            if not self._stop:
                # 只有在未停止时才记录警告
                self.logger.warning("Batch collection timeout, no frames available")
            return []
        
        return batch

    async def stop(self) -> None:
        self._stop = True
        self._new_event.set()

    async def _check_and_switch_mode(self) -> None:
        """
        检查并切换batch/single模式
        
        根据当前积压情况、丢帧率和推理时延决定是否切换模式
        """
        # 在锁保护下获取状态，避免竞态条件
        async with self._lock:
            buffer_count = self._frame_queue.qsize()
            should_batch = self._should_use_batch()
            should_single = self._should_use_single()
            pending_count = len(self._pending_queue)
            drop_ratio = self.dropped / max(1, self.pushed)
        
        # 在锁外执行切换（避免死锁）
        if should_batch and not self._batch_mode:
            self._batch_mode = True
            self.logger.info(
                f"🔄 Switching to BATCH mode | "
                f"Buffer: {buffer_count}, Pending: {pending_count}, "
                f"Drop ratio: {drop_ratio:.2%}"
            )
        elif should_single and self._batch_mode:
            self._batch_mode = False
            self.logger.info(
                f"🔄 Switching to SINGLE mode | "
                f"Buffer: {buffer_count}, Pending: {pending_count}"
            )
    
    async def _wait_for_token(self) -> bool:
        """
        等待token bucket中的token可用（限流）
        
        Returns:
            True if token acquired and should continue, False if should stop
        """
        if self.max_infer_fps <= 0:
            return True
        
        # Busy-wait is avoided: compute exact sleep until next token
        while not self._tb.take(1.0):
            if self._stop:
                return False
            wait_s = self._tb.time_to_next(1.0)
            # Defensive clamp: never sleep negative / too tiny loops
            await asyncio.sleep(max(0.001, wait_s))
        
        return not self._stop
    
    async def _process_batch_mode(self) -> None:
        """
        处理batch模式：收集batch并执行推理
        
        收集帧到batch，然后调用推理函数处理batch
        """
        # 收集batch
        batch = await self._collect_batch()
        if len(batch) == 0:
            # 重置事件标志，避免空转循环
            self._new_event.clear()
            # 没有帧可用时，短暂等待或考虑切换回single模式
            await asyncio.sleep(0.1)  # 避免忙等待
            return
        
        # 检查infer_fn是否支持batch（通过检查是否有infer_batch属性）
        # 使用更安全的方式检查
        detector = None
        if hasattr(self.infer_fn, '__self__'):
            detector = self.infer_fn.__self__
            if hasattr(detector, 'infer_batch'):
                # 使用batch推理（_process_batch内部会计算时延）
                t0 = now_ms()
                outputs = await self._process_batch(batch)
                t1 = now_ms()
                # 使用实际测量的batch总时延（更准确）
                batch_infer_ms = t1 - t0
            else:
                # Fallback: 逐个处理（但保持batch模式以收集更多帧）
                t0 = now_ms()
                outputs = []
                for pkt in batch:
                    output = await self.infer_fn(pkt)
                    outputs.append(output)
                t1 = now_ms()
                batch_infer_ms = int(t1 - t0)
        else:
            # Fallback: 逐个处理（但保持batch模式以收集更多帧）
            t0 = now_ms()
            outputs = []
            for pkt in batch:
                output = await self.infer_fn(pkt)
                outputs.append(output)
            t1 = now_ms()
            batch_infer_ms = int(t1 - t0)
        
        # 处理每个输出
        for output in outputs:
            self.processed += 1
            self.total_processed += 1
            self.batch_processed += 1
            # 使用batch总时延（保守估计）
            if hasattr(output, 'infer_ms') and output.infer_ms > 0:
                self.infer_ms_win.add(output.infer_ms)
            else:
                # 使用平均时延
                avg_ms = batch_infer_ms / max(1, len(batch))
                self.infer_ms_win.add(avg_ms)
        
        self.batch_count += 1
        self.last_infer_ms = batch_infer_ms
    
    async def _process_single_mode(self) -> None:
        """
        处理single模式：处理单个帧
        
        从队列中取出一个帧并执行推理
        """
        pkt = await self.pop_latest()
        if pkt is None:
            return

        t0 = now_ms()
        output = await self.infer_fn(pkt)
        t1 = now_ms()

        # print(f"推理成功：{int(time.time() * 1000)}")

        self.processed += 1
        self.total_processed += 1
        self.last_infer_ms = int(t1 - t0)
        
        # 记录推理时延（优先使用output中的infer_ms，否则使用总耗时）
        if hasattr(output, 'infer_ms') and output.infer_ms > 0:
            self.infer_ms_win.add(output.infer_ms)
        else:
            self.infer_ms_win.add(self.last_infer_ms)
    
    def _report_inference_stats(self, report_every_s: float, next_report: float) -> float:
        """
        报告推理统计信息
        
        Args:
            report_every_s: 报告间隔（秒）
            next_report: 下次报告时间戳
            
        Returns:
            更新后的next_report时间戳
        """
        current_time = time.time()
        if current_time < next_report:
            return next_report
        
        drop_ratio = self.dropped / max(1, self.pushed)
        infer_p50 = self.infer_ms_win.p50() if len(self.infer_ms_win) > 0 else 0.0
        infer_p95 = self.infer_ms_win.p95() if len(self.infer_ms_win) > 0 else 0.0
        infer_p99 = self.infer_ms_win.p99() if len(self.infer_ms_win) > 0 else 0.0
        actual_fps = self.processed / report_every_s if report_every_s > 0 else 0.0
        
        mode_str = "BATCH" if self._batch_mode else "SINGLE"
        batch_info = f" | Batches: {self.batch_count} ({self.batch_processed} frames)" if self.batch_count > 0 else ""
        buffer_info = f" | Buffer: {self._frame_queue.qsize()}/{self.buffer_size}"
        overflow_info = f" | Overflow: {self.buffer_overflow}" if self.buffer_overflow > 0 else ""
        
        self.logger.info(
            f"🔧 Inference [{mode_str}] | "
            f"Frames: {self.pushed} pushed, {self.processed} processed, {self.dropped} dropped ({drop_ratio*100:.1f}%) | "
            f"Infer Latency: {infer_p50:.0f}/{infer_p95:.0f}/{infer_p99:.0f}ms (p50/p95/p99) | "
            f"Rate: {actual_fps:.1f} fps (target: {self.max_infer_fps:.1f} fps) | "
            f"Last PTS: {self.last_pts}{buffer_info}{overflow_info}{batch_info}"
        )
        # 重置计数器用于下次报告
        self.pushed = 0
        self.processed = 0
        self.dropped = 0
        self.buffer_overflow = 0
        self.batch_count = 0
        self.batch_processed = 0
        
        return current_time + report_every_s

    async def loop(self, *, report_every_s: float = 2.0) -> None:
        """
        Main loop:
        - Wait for frames
        - Check if batch mode should be enabled/disabled
        - Process single frame or batch based on mode
        
        Pipeline流程：
        1. 等待帧到达
        2. 检查并切换模式
        3. 等待token（限流）
        4. 根据模式处理（batch或single）
        5. 报告统计信息
        """
        next_report = time.time() + report_every_s

        while not self._stop:
            # Wait until at least one frame is available
            await self._new_event.wait()
            if self._stop:
                break

            # 1. 检查并切换模式
            await self._check_and_switch_mode()

            # 2. 等待token（限流）
            if not await self._wait_for_token():
                break

            # 3. 根据模式处理
            if self._batch_mode:
                await self._process_batch_mode()
            else:
                await self._process_single_mode()

            # 4. 报告统计信息
            next_report = self._report_inference_stats(report_every_s, next_report)
    
    async def _process_batch(self, batch: list[FramePacket]) -> list[InferOutput]:
        """
        处理batch，调用infer_fn的infer_batch方法
        保持PTS映射关系
        """
        # 提取frames
        frames = [pkt.frame for pkt in batch]
        
        # 记录batch开始时间
        ts_batch_start = now_ms()
        
        # 调用batch推理（使用更安全的方式检查）
        detector = None
        if hasattr(self.infer_fn, '__self__'):
            detector = self.infer_fn.__self__
        
        if detector and hasattr(detector, 'infer_batch'):
            batch_results = detector.infer_batch(frames)
        else:
            # Fallback: 逐个推理
            batch_results = []
            for frame in frames:
                result = await self.infer_fn(FramePacket(
                    pts=0,  # 临时值，会被覆盖
                    ts_sender_ms=0,
                    frame=frame,
                    ts_recv_ms=0,
                ))
                batch_results.append(result.dets)
        
        ts_batch_end = now_ms()
        batch_infer_ms = ts_batch_end - ts_batch_start
        
        # 构建InferOutput列表，保持PTS映射
        outputs = []
        for i, (pkt, detections) in enumerate(zip(batch, batch_results)):
            # 计算推理时延（使用当前batch的实际时延，平均分配）
            infer_ms = batch_infer_ms // max(1, len(batch))
            # 所有帧使用相同的 ts_infer（batch开始时间），因为batch是并行处理的
            ts_infer = ts_batch_start
            
            output = InferOutput(
                pts=pkt.pts,
                ts_sender_ms=pkt.ts_sender_ms,
                ts_infer_ms=ts_infer,
                infer_ms=infer_ms,
                dets=detections,
            )
            outputs.append(output)
        
        return outputs