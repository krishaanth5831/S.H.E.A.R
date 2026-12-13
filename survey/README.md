# Survey: look at the basil from several sides, then pick a few cut points

> **DROPPED 2026-12-13 (K7: "trash the survey idea").** The birdseye camera's YOLO cut point (the >= 0.65 lock, `vision/cut_lock.py`) is what counts now; teleop + recording live in `rig/`. Kept for the record: a real-arm survey ran once (safe, mostly missed the plant); the claw lens is still the unverified spec guess, and the claw put the pot mat 6 cm below the table.

K7, 2026-12-13: the plant is dense, so the arm surveys it first and comes up with a few cut points. The cutting
policy goes in afterwards and cuts them. **This is built but not used yet.** The basil model (`vision/`) must be good
enough before episode recording starts.

The rule (`rule/select_basil.py`, K7's words): cut only the **largest 10 leaves that also shade the small inner leaves
that are still growing**. The model still finds every leaf: the rule needs the small ones to know what is shaded.

## The chain

| Step | Env | Command | Writes |
|---|---|---|---|
| 0. Measure the pot (centre from the arm base's middle, heights) | | edit `survey/setup.json` (fields: `rig.Setup`) | `setup.json` |
| 1. Plan the views + RRT routes | lerobot | `python survey/views.py [--windowed]` | `survey/plan.json` |
| 2. Drive the arm, one picture per view | lerobot | `python survey/run.py` (dry) | `survey/runs/<time>/` |
| 3. The basil model on each picture | ripeness | `python survey/detect.py survey/runs/<time>` | `detections.json` |
| 4. 3D leaves -> the rule -> cut points | lerobot | `python survey/fuse.py survey/runs/<time> [--windowed]` | `cutpoints.json` |

`cutpoints.json` is in the arm base frame (m, z up). Per cut it holds the cut point, the petiole's direction away
from the stem (what `sim/cutpose.py` needs), the leaf length and the views it was seen in.

## Without the arm

```bash
python survey/run.py --camera synth --seed 3          # a drawn basil plant, pictured from each planned view
python survey/fuse.py survey/runs/<time> --truth-labels --windowed
python survey/check_survey.py [--yolo] [--windowed]   # PASS/FAIL against the drawn plant's truth
python rule/check_basil.py [--windowed]               # the rule on hand-made plants
python survey/upright.py                              # the picture-turning sign
```

## ⚠️ Before the real arm

- **The pot must stand well below the arm's base.** In the sim model the wrist camera hardly sees the plant from
  outside its keep-out when the pot stands on the arm's own table: 0 usable views. The jaw sits ~10 cm in front of
  the lens, and the arm is too short to stand back. With the pot 20 cm lower the views see 54 % of the plant (38 %
  from two angles). With it 30 cm lower, 7 views at least 12 deg apart see 79 % (67 % from two angles). So the arm
  needs a riser, or the pot a
  lower shelf. That's K7's call, and the riser then goes into `rig.py` as an obstacle.
- **The far side of the plant isn't seen.** Every view is from the arm's side. A pot turn between two surveys, or a
  fixed second camera, would cover it. Not built: K7's call.
- **Lens:** `calibrate_camera.py` (checkerboard) replaces the sim's guess. **Camera on the wrist:** the sim's
  mount pose (`rig.CLAW_*`), unverified. A hand-eye calibration isn't built yet. Both errors go straight into every
  3D cut point.
- The real-arm path (`run.py --arm remote`) has never run. Its header lists the order to follow first.
- Most survey pictures come out rolled (often upside down). `detect.py` turns each one upright before the model
  runs, because the model only saw upright plants.

## Choices Claude made that K7 didn't (all settings, all unverified)

- "Shades": light from straight above; small = at most half the largest leaf's length; the big blade at least 1 cm
  higher, with the small leaf under its footprint (0.6 x its length) and nearer the plant's middle.
- "Largest 10 that shade" is read as the 10 largest of the shading leaves (`pick_from="shaders"`). The other reading,
  the 10 largest leaves of which the shading ones are cut, is `pick_from="largest"`.
- A cap of a third of the leaves found per pass (common basil advice), at least 2 views per leaf, and the cut point
  seen at least once.
- 8 views; the jaw shut during the survey; 20 deg/s along routes; 1 s settle before each picture.
