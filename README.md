1) 项目目标 构建一个本地可复现的 WebRTC 实时视频流传输 + 目标检测推理 + 结果回传 的端到端系统。 设备 A 采集/读取视频并通过 WebRTC 发送给设备 B；设备 B 对视频流进行实时推理，并将检测结果（或叠加可视化视频）回传给设备 A。 2) 系统拓扑与职责边界 设备 A（Sender/Client） 输入源：优先使用 视频文件（后续再扩展摄像头）。 通过 WebRTC 发送视频 track 给 B。 通过 DataChannel 发送每帧元信息（frame meta）： pts（帧标识） ts_sender_ms（A 侧发送时间戳） 接收 B 侧回传的推理结果（DataChannel）或回传视频（WebRTC track）。 计算并输出端到端延迟统计（p50/p95、fps 等）。 设备 B（Receiver/Server + Inference） 通过 HTTP signaling（/offer）与 A 建立 WebRTC 连接。 接收 A 的视频 track（持续打印 recv_fps 与 last_shape 说明接收链路正常）。 接收 DataChannel 的 frame_meta，建立 pts -> ts_sender_ms 映射（用于延迟统计透传）。 对视频帧执行 ONNXRuntime 推理（CPU 或 CUDA），并回传： det payload（含时间戳） 或者叠加框后的回传视频 track（可选方案） 3) 推理与实时性要求（核心需求） 推理框架 推理采用 Tensorrt。 模型：你计划使用 YOLO-World（prompt 固定后导出pt转tensorrt）。 实时流处理策略（必须明确） 帧率与推理速率解耦：接收 fps 可能 > 推理 fps。 推理调度策略：推荐 latest-frame-wins（最新帧覆盖旧帧），避免积压导致延迟发散。 需要明确行为： “未推理完新帧到达怎么办？” → 丢弃/覆盖旧帧（而不是排队） “是否需要组帧成视频再推理？” → 不需要，直接逐帧推理 “是否按 N 帧批量推理？” → 可选，但优先逐帧、限 infer_fps 4) 端到端延迟统计（必须交付） 目标：在 A 端输出可解释的延迟指标，至少包含： e2e_ms = A_now - ts_sender_ms（同机时钟，可信） 可选拆分（若允许 A/B 时钟不同步则为近似）： up+infer_ms = ts_infer_ms - ts_sender_ms down_ms = A_now - ts_infer_ms 数据链路要求： A 端发送 frame_meta {pts, ts_sender_ms} 到 B B 端推理完成后回传 det payload 包含： frame_id pts ts_sender_ms ts_infer_ms infer_ms dets 5) 配置与工程化要求 推理参数要集中管理到 config（YAML）中，便于切换： providers（CPU/CUDA） max_infer_fps conf_thres/iou_thres 输入尺寸 不需要 labels 文件：只返回 cls_id 即可，labels_path 需允许为空。 要求服务稳定，异常不可 silent fail： runner/task 的异常必须打印并可定位 入口代码必须保证 event loop 一致、生命周期清晰


任务与需求拆解（按交付里程碑分解，避免继续陷入 loop/async 盲区）

下面是你接下来可以直接照着推进的任务清单，每条都给了验收口径（Definition of Done）。

M0：链路验收（不推理）

WebRTC 基础链路（视频 A→B）

DoD：B 端持续输出 recv_fps 与 last_shape，无间歇性掉线

DataChannel 协议跑通（A→B frame_meta）

DoD：B 端能按 pts 打印 meta 接收情况；断线重连后 session_id 可区分新旧会话

Loopback 回传（B→A：det payload 或回传视频二选一先做 det）

DoD：A 端能稳定接收 payload，并做基本统计（收到多少、延迟多少）

M1：实时调度闭环（latest-frame-wins 必须落地）

Runner：latest-frame-wins + infer_fps throttle

DoD：

推理慢时不会积压（队列长度恒为 0/1）

drop ratio 可观测（例如每 5s 报一次 dropped/processed）

event loop 生命周期清晰：启动后必定进入 loop；退出必定 cancel 并打印原因

M2：TensorRT 推理接入（功能正确 + 可观测）

TRT detector（engine load + preprocess + postprocess）

DoD：离线单图推理通过；输出 dets（cls_id、score、xyxy）符合预期

在线推理闭环（B 端推理 + 回传 det payload）

DoD：det payload 必含：frame_id/pts/ts_sender_ms/ts_infer_ms/infer_ms/dets

M3：端到端延迟统计（A 端交付）

A 端 e2e_ms 指标与滑窗统计

DoD：A 端定频输出 p50/p95、recv_fps、infer_fps、e2e_ms、drop_ratio
e2e_ms = A_now - ts_sender_ms（这个是强可信口径）