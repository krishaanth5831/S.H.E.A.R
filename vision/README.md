# Real-rig vision: basil leaves and their cut points

K7, 2026-12-09: S.H.E.A.R moves to the real rig with a supermarket basil plant (B.L.U.S.H stays in the sim).
The model is YOLO11n-pose. For each leaf it gives a box, keypoint 0 = the **cut point** (where the petiole
meets the stem), and keypoint 1 = where the petiole meets the leaf blade. The rows have the same layout as
`sim/labels.py`. The viewer draws a **green box** around every cut point.

Run everything in the `ripeness` env, from the repo root.

| Step | Command |
|---|---|
| 0. Check the chain on drawn pictures (PASS/FAIL) | `python vision/check_pipeline.py [--windowed]` |
| 1. Take photos (SPACE saves one per camera) | `python vision/capture.py` |
| 2. Label: box, cut point, along the petiole | `python vision/label.py` |
| 3. Build the set (split by session) | `python vision/make_dataset.py` |
| 4. Train (under the 9 GB cap) | `vision/train.sh v1` |
| 5. Watch it, live or on saved photos | `python vision/live.py runs/basil_v1/weights/best.pt [--images DIR]` |
| 6. Let it draft labels for new photos, then fix them in step 2 | `python vision/prelabel.py runs/basil_v1/weights/best.pt` |

The loop: label about 30 photos by hand, train, let the model draft the next batch, fix the drafts, retrain.

⚠️ Label every leaf you can see on a photo. An unlabelled leaf trains as background. A supermarket pot is
dozens of crowded seedlings, so thin it to a few stems first.

⚠️ A cut point here is a pixel. The arm needs a 3D point, which takes a calibrated camera plus a second view
(or a pot at a fixed, measured spot). That isn't built yet. Keep the cameras where they are once photos start.

⚠️ Which leaves to cut is the rule's job (`rule/select_leaves.py`), not the model's. The rule was written
for tomato (trusses, a 16-leaf floor), so basil needs its own settings. Those are K7's to pick.

## Starter model from drawings: `basil_synth_v0` (2026-12-10)

There were no basil photos yet, so the starter model is trained only on drawn pictures from `synth.py`. It draws
a small 3D basil plant with leaf pairs turned 90° at each node, drooping and cupped ovate blades, veins, gloss
and pale undersides. The pictures cover claw-close to across-the-rig cameras, real background photos (B.L.U.S.H
Open Images negatives), aluminium and arm-like shapes, pots, lens distortion, blur and JPEG noise. The labels
are exact.

```bash
python vision/synth.py --n 1200                         # 1,200 train + 240 val pictures in data/synth/
python vision/make_dataset.py --src data/synth
DATA=$PWD/vision/data/synth/yolo/basil.yaml DEVICE=cpu WORKERS=2 BATCH=8 EPOCHS=30 vision/train.sh synth_v0
python vision/fetch_real_test.py                        # 18 Wikimedia Commons basil photos, test only
python vision/live.py runs/basil_synth_v0/weights/best.pt --images data/real_test --save /tmp/basil_real
```

⚠️ It is a starter for the live view and for `prelabel.py`'s drafts. It is not a model to cut with: drawings
aren't photos, and its cut points are pixels.
