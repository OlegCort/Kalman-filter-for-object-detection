"""Play a video with the annotated centres drawn on it, to check by eye that they stay on the object.

Reads the CSV written by annotate_video.py (frame, time_s, x, y, visible). On every annotated frame it draws a
box of fixed size and a cross at the clicked centre, plus a short trail of earlier centres. Frames between
two annotations (with --step > 1) show the previous annotation in gray.

Usage:
    python review_annotations.py data/one_rural_car.mp4                       # play in a window
    python review_annotations.py data/one_rural_car.mp4 --start 300            # start at frame 300
    python review_annotations.py data/one_rural_car.mp4 --save data/review.mp4 # write an overlay video instead

Controls (in the window):
    space        pause / play
    d / a        one frame forward / back (pauses)
    + / -        faster / slower
    q or Esc     quit
If a frame is wrong, note its number (bottom left) and fix it with: annotate_video.py <video> --start <frame>
"""
import argparse
import os

import cv2

from annotate_video import FrameReader, load_csv

GREEN, ORANGE, GRAY, RED = (0, 255, 0), (0, 200, 255), (160, 160, 160), (0, 0, 255)


def draw(frame, k, ann, box, trail_len=30):
    """Draw the annotation of frame k (or the last one before it) on a copy of the frame."""
    img = frame.copy()
    earlier = [f for f in ann if f <= k]
    last = max(earlier) if earlier else None
    if last is not None and last != k and not any(f > k for f in ann):
        last = None                                             # past the last annotation: nothing to show
    for f in sorted(earlier)[-trail_len:]:                      # trail of earlier centres
        x, y, vis = ann[f]
        if vis and k - f <= trail_len:
            cv2.circle(img, (int(x), int(y)), 2, ORANGE, -1)
    if last is None:
        label, color = "not annotated", RED
    else:
        x, y, vis = ann[last]
        exact = last == k
        color = GREEN if exact else GRAY
        if vis:
            h = box // 2
            cv2.rectangle(img, (int(x) - h, int(y) - h), (int(x) + h, int(y) + h), color, 2)
            cv2.drawMarker(img, (int(x), int(y)), color, cv2.MARKER_CROSS, 12, 1)
            label = "annotated" if exact else f"last annotation: frame {last}"
        else:
            label, color = "marked not visible", RED
    text = f"frame {k}   {label}"
    for thick, c in ((4, (0, 0, 0)), (1, color if color != GRAY else (255, 255, 255))):
        cv2.putText(img, text, (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, thick + 1)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--csv", help="annotation file (default: <video>.clicks.csv)")
    p.add_argument("--start", type=int, default=0, help="first frame to show (default 0)")
    p.add_argument("--box", type=int, default=30, help="side of the drawn box in video pixels (default 30)")
    p.add_argument("--save", help="write the overlay to this video file instead of showing a window")
    p.add_argument("--max-height", type=int, default=900, help="display height in pixels (default 900)")
    args = p.parse_args()

    path = args.csv or os.path.splitext(args.video)[0] + ".clicks.csv"
    ann = load_csv(path)
    if not ann:
        raise SystemExit(f"no annotations in {path}")
    video = FrameReader(args.video)
    if not 0 <= args.start < video.n:
        raise SystemExit(f"--start must be between 0 and {video.n - 1}")
    print(f"{len(ann)} annotated frames from {path}; video has {video.n} frames at {video.fps:.2f} fps")

    if args.save:                                               # no window: write every frame with the overlay
        first = video.get(args.start)
        h, w = first.shape[:2]
        out = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), video.fps, (w, h))
        for k in range(args.start, video.n):
            frame = first if k == args.start else video.get(k)
            if frame is None:
                break
            out.write(draw(frame, k, ann, args.box))
        out.release()
        print(f"wrote {args.save}")
        return

    win = "review: space pause | d/a step | +/- speed | q quit"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    k, paused, speed = args.start, False, 1.0
    while 0 <= k < video.n:
        frame = video.get(k)
        if frame is None:
            break
        img = draw(frame, k, ann, args.box)
        scale = min(1.0, args.max_height / img.shape[0])
        cv2.imshow(win, cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        key = cv2.waitKey(0 if paused else max(1, int(1000 / (video.fps * speed)))) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
            continue                                            # redraw the same frame
        if key == ord("d"):
            paused, k = True, min(k + 1, video.n - 1)
        elif key == ord("a"):
            paused, k = True, max(k - 1, 0)
        elif key in (ord("+"), ord("=")):
            speed = min(speed * 2, 8)
            print(f"speed x{speed:g}")
        elif key == ord("-"):
            speed = max(speed / 2, 0.125)
            print(f"speed x{speed:g}")
        elif not paused:
            k += 1
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
