"""make_dataset.py: the labelled photos -> an Ultralytics pose dataset (symlinks + basil.yaml), split BY SESSION.

    python vision/make_dataset.py                       # the last session is val, the rest train
    python vision/make_dataset.py --val s20261210_1400 s20261211_0930
    python vision/make_dataset.py --src <dir>           # any folder with images/<session>/ + labels/<session>/

Split by session, never by photo: two photos a second apart are near-copies, and a split by photo would score
the model on pictures it has as good as seen. With one session there is nothing honest to validate on, so it
refuses unless --frame-split (then the score means little).
"""
import argparse
import pathlib
import shutil

from basil import CLASSES, DATA, FLIP_IDX, KPT_SHAPE


def build(src, out, val=None, frame_split=False):
    sessions = sorted(d.name for d in (src / "labels").glob("s*") if any(d.glob("*.txt")))
    if not sessions:
        raise SystemExit(f"no labels under {src / 'labels'}: label some photos with vision/label.py first")
    pairs = {s: [(src / "images" / s / (t.stem + ".jpg"), t) for t in sorted((src / "labels" / s).glob("*.txt"))]
             for s in sessions}
    if val:
        split = {s: ("val" if s in val else "train") for s in sessions}
    elif len(sessions) > 1:
        split = {s: ("val" if s == sessions[-1] else "train") for s in sessions}
    elif frame_split:
        split = None
    else:
        raise SystemExit("only one session: take a second one (other light or pot turn), or pass --frame-split")

    if out.exists():
        shutil.rmtree(out)
    counts = {"train": 0, "val": 0}
    for s, ps in pairs.items():
        for k, (img, lab) in enumerate(ps):
            part = split[s] if split else ("val" if k % 5 == 4 else "train")   # 1 in 5 photos to val
            for kind, f in (("images", img), ("labels", lab)):
                dst = out / kind / part / f"{s}__{f.name}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(f.resolve())
            counts[part] += 1
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (out / "basil.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\n"
        f"kpt_shape: [{KPT_SHAPE[0]}, {KPT_SHAPE[1]}]\nflip_idx: [{', '.join(map(str, FLIP_IDX))}]\n"
        f"names:\n{names}\n")
    print(f"train {counts['train']}  val {counts['val']}  ({len(sessions)} sessions) -> {out / 'basil.yaml'}")
    return out / "basil.yaml"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=None, help="default: <src>/yolo")
    ap.add_argument("--val", nargs="*", default=None)
    ap.add_argument("--frame-split", action="store_true")
    a = ap.parse_args()
    build(a.src, a.out or a.src / "yolo", a.val, a.frame_split)
