"""Click-per-frame annotation of one object's centre in a video.

Shows the video one frame at a time; you click the centre of the object and the script moves on.
The result is a CSV with one row per annotated frame, in original-video pixels:

    frame, time_s, x, y, visible

`visible` is 0 for frames marked "object not visible" (x and y are then empty). The CSV is
written after every click, and an existing CSV is resumed, so you can stop at any time.

Usage:
    python annotate_video.py data/one_rural_car.mp4              # every frame
    python annotate_video.py data/one_rural_car.mp4 --step 3     # every 3rd frame (30 fps -> 10 fps)
    python annotate_video.py data/one_rural_car.mp4 --step 3 --start 300   # start at frame 300

Controls (in the video window):
    left click        set the centre on this frame, go to the next frame
    n or space        object not visible on this frame, go to the next frame
    b or backspace    go back one frame (to correct it)
    q or Esc          save and quit
The inset in the top-left corner is a 4x zoom around the cursor, for precise clicks.
"""
import argparse
import csv
import os

import cv2

ZOOM, ZOOM_HALF = 4, 25          # inset: (2 * ZOOM_HALF) display pixels around the cursor, enlarged ZOOM times
FIELDS = ["frame", "time_s", "x", "y", "visible"]


def load_csv(path):
    """Return {frame: (x, y, visible)} from an existing annotation file, or {} if there is none."""
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            vis = int(row["visible"])
            out[int(row["frame"])] = (float(row["x"]) if vis else None, float(row["y"]) if vis else None, vis)
    return out


def save_csv(path, ann, fps):
    """Write all annotations sorted by frame; via a temporary file, so a crash never leaves half a file."""
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for k in sorted(ann):
            x, y, vis = ann[k]
            w.writerow([k, f"{k / fps:.4f}", f"{x:.1f}" if vis else "", f"{y:.1f}" if vis else "", vis])
    os.replace(tmp, path)


class FrameReader:
    """Frames by index: sequential reads when moving forward, a seek otherwise."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video {path}")
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.pos = 0                                  # index of the frame the next read() returns

    def get(self, k):
        if k < self.pos or k > self.pos + 30:         # far away or backwards: seek
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            self.pos = k
        while self.pos < k:                           # short forward gap: decode through it (exact)
            self.cap.grab()
            self.pos += 1
        ok, frame = self.cap.read()
        self.pos += 1
        return frame if ok else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", help="CSV file (default: <video>.clicks.csv)")
    p.add_argument("--step", type=int, default=1, help="annotate every STEP-th frame (default 1)")
    p.add_argument("--start", type=int, help="start at this frame instead of the first frame not yet annotated "
                                              "(moved forward to the next multiple of STEP)")
    p.add_argument("--max-height", type=int, default=900, help="display height in pixels (default 900)")
    args = p.parse_args()

    out = args.out or os.path.splitext(args.video)[0] + ".clicks.csv"
    video = FrameReader(args.video)
    frames = list(range(0, video.n, args.step))
    ann = load_csv(out)
    todo = [k for k in frames if k not in ann]
    if args.start is not None:                               # first frame on the STEP grid at or after --start
        if not 0 <= args.start < video.n:
            raise SystemExit(f"--start must be between 0 and {video.n - 1}")
        i = next(j for j, k in enumerate(frames + [video.n]) if k >= args.start)
        i = min(i, len(frames) - 1)
    else:
        i = frames.index(todo[0]) if todo else len(frames) - 1   # resume at the first frame not yet annotated
    print(f"{video.n} frames at {video.fps:.2f} fps; annotating {len(frames)} (every {args.step}); "
          f"{len(frames) - len(todo)} already done; starting at frame {frames[i]}; saving to {out}")

    first = video.get(0)
    scale = min(1.0, args.max_height / first.shape[0])       # display size; clicks are mapped back
    win = "annotate: click centre | n/space not visible | b back | q quit"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    state = {"click": None, "mouse": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            state["mouse"] = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)

    cv2.setMouseCallback(win, on_mouse)

    while 0 <= i < len(frames):
        k = frames[i]
        frame = video.get(k)
        if frame is None:
            print(f"could not read frame {k}; stopping")
            break
        base = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        state["click"] = None
        while True:
            img = base.copy()
            # earlier clicks as a short trail, this frame's existing annotation as a ring
            trail = [ann[f] for f in frames[max(0, i - 15):i] if f in ann and ann[f][2]]
            for x, y, _ in trail:
                cv2.circle(img, (int(x * scale), int(y * scale)), 2, (0, 200, 255), -1)
            if k in ann and ann[k][2]:
                cv2.circle(img, (int(ann[k][0] * scale), int(ann[k][1] * scale)), 7, (0, 255, 0), 2)
            status = f"frame {k}/{video.n - 1}   done {sum(f in ann for f in frames)}/{len(frames)}"
            if k in ann and not ann[k][2]:
                status += "   [marked not visible]"
            cv2.putText(img, status, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(img, status, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            if state["mouse"]:                                # zoom inset around the cursor
                mx, my = state["mouse"]
                h, w = base.shape[:2]
                x0, y0 = min(max(mx - ZOOM_HALF, 0), w - 2 * ZOOM_HALF), min(max(my - ZOOM_HALF, 0), h - 2 * ZOOM_HALF)
                patch = cv2.resize(base[y0:y0 + 2 * ZOOM_HALF, x0:x0 + 2 * ZOOM_HALF], None, fx=ZOOM, fy=ZOOM,
                                   interpolation=cv2.INTER_NEAREST)
                c = (mx - x0) * ZOOM, (my - y0) * ZOOM
                cv2.drawMarker(patch, c, (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
                img[:patch.shape[0], :patch.shape[1]] = patch
                cv2.rectangle(img, (0, 0), (patch.shape[1], patch.shape[0]), (255, 255, 255), 1)
            cv2.imshow(win, img)
            key = cv2.waitKey(20) & 0xFF

            if state["click"]:
                cx, cy = state["click"]
                ann[k] = (cx / scale, cy / scale, 1)
                save_csv(out, ann, video.fps)
                i += 1
                break
            if key in (ord("n"), ord(" ")):
                ann[k] = (None, None, 0)
                save_csv(out, ann, video.fps)
                i += 1
                break
            if key in (ord("b"), 8, 127):                    # b, backspace (8 on Linux/Windows, 127 on macOS)
                i = max(0, i - 1)
                break
            if key in (ord("q"), 27):
                i = -1
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:   # window closed
                i = -1
                break

    cv2.destroyAllWindows()
    save_csv(out, ann, video.fps)
    print(f"saved {len(ann)} annotated frames to {out}")


if __name__ == "__main__":
    main()
