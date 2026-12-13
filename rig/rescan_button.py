"""rescan_button.py: a small window with a RESCAN button for teleop.sh / record.sh (K7 2026-12-13: "add a button to
rescan for a cutpoint").

    python rig/rescan_button.py          # the scripts start it next to lerobot and close it again

Click the button (or press r / space with the window focused): the birdseye lock is dropped and the next cut point
the model sees at >= 0.65 locks instead (rig/overlay.py). How: it touches TRIGGER; the robot
(so101_remote_shear.get_observation) sees the file's time change and releases the lock. A separate process, because
lerobot-record owns the main thread and its keys are terminal-only on Wayland. q / Esc / closing the window ends it.
"""
import pathlib
import time

import cv2
import numpy as np

TRIGGER = pathlib.Path("~/.cache/shear_rig/rescan").expanduser()   # read by so101_remote_shear.py
W, H = 320, 140
WIN = "S.H.E.A.R cut point"
FLASH_S = 0.6            # the button shows "rescanning" this long after a click


def touch():
    TRIGGER.parent.mkdir(parents=True, exist_ok=True)
    TRIGGER.write_text(str(time.time()))


def main():
    state = dict(clicked=0.0, n=0)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and 20 <= x <= W - 20 and 20 <= y <= H - 40:
            touch()
            state.update(clicked=time.monotonic(), n=state["n"] + 1)

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        img = np.full((H, W, 3), 40, np.uint8)
        busy = time.monotonic() - state["clicked"] < FLASH_S
        cv2.rectangle(img, (20, 20), (W - 20, H - 40), (0, 140, 255) if busy else (0, 170, 0), -1)
        cv2.putText(img, "RESCANNING" if busy else "RESCAN", (60 if busy else 95, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
        cv2.putText(img, f"click, or r / space   (rescans: {state['n']})", (20, H - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (220, 220, 220), 1)
        cv2.imshow(WIN, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("r"), ord(" ")):
            touch()
            state.update(clicked=time.monotonic(), n=state["n"] + 1)
        if k in (ord("q"), 27):
            break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
