python apps/device_b_server.py --host 0.0.0.0 --port 8000 --max_infer_fps 30 --log_level DEBUG


python apps/device_a_sender.py --signaling_url http://127.0.0.1:8000/offer --video ./assets/videos/demo_video.mp4 --meta_every_n 1 --log_level INFO

