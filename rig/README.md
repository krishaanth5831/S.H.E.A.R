# rig: teleop + recording on the real arm, with the basil cut point in the camera feed

The follower runs on the Pi (`so101-remote-teleop` host, live mode, started by K7 in their own SSH terminal). The
leader is on this laptop. lerobot drives the arm through the Pi and records what it sees, the same way B.L.U.S.H
records.

```bash
~/miniforge3/envs/lerobot/bin/pip install -e rig/plugin   # once: --robot.type=so101_remote_shear in the lerobot env
rig/scripts/teleop.sh                                     # teleop with the YOLO view, nothing recorded
rig/scripts/record.sh                                     # record episodes -> krish5831/shear_real_teleop_v1 (local)
rig/scripts/record.sh --resume                            # add episodes to the same dataset
```

- **Birdseye:** gets a green box on every cut point the model sees. Once one is seen at >= 0.65 (K7 2026-12-13),
  only that one stays. It is tracked every frame, so it doesn't flicker, and turns orange while tracking is lost.
  The frames carry markers only, no text.
- **Claw:** stays clean (`--robot.overlay_claw=true` to draw there too).
- **RESCAN window:** a small window next to lerobot. Click it, or press r or space in it, to drop the lock; the next
  cut point at >= 0.65 then locks.
- **Automatic release:** the lock is also dropped when the arm folds back to rest (each episode starts there), and
  after 3 s with tracking lost.
- **Keys on Wayland:** the arrow keys don't work, so type in the lerobot terminal: `n` = next episode,
  `r` = re-record, `q` = quit.
- **YOLO:** runs in the `ripeness` env (`yolo_worker.py`, from B.L.U.S.H 5c84f8a). On the CPU it takes about 35 ms a
  run, in its own thread. A new lock is seeded on the frame the model saw, then tracked to the current frame.
- **Log:** each frame's lock state and the Pi's arm status go to `~/.cache/shear_rig/frames/*.jsonl`.

Checks run on 2026-12-13:

| What | Setup | Result |
|---|---|---|
| Reading frames | Real Pi, read-only | `get_observation` median 7.5 ms, p95 12 ms (budget 33 ms) |
| Full recording | `lerobot-record` against the loopback host | 29.2 Hz, `robot_type` `so_follower`, both videos decode, colours right |
| Teleop + rescan | Real teleop | The rescan released the lock and a new cut point locked |
