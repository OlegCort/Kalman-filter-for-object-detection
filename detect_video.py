"""Run a pretrained YOLO26 detector (ONNX) over a video and save every detection to a CSV.

The detector is YOLO26s trained on VisDrone2019-DET (drone-view footage), community weights from
https://huggingface.co/betty0/uav-traffic-vision (file yolo26s_visdrone_640.onnx, academic use only).
The ONNX graph is end-to-end: it outputs at most 300 boxes per image, already without duplicates, so no NMS
step is needed (the same holds on the edge device).

The CSV has one row per detection, boxes in original-video pixels:

    frame, time_s, cls, name, score, x1, y1, x2, y2

Frames with no detection have no row. The detections are the only input of the Kalman filter; the hand
clicks (annotate_video.py) are used only to measure the error.

Usage:
    python detect_video.py data/one_rural_car.mp4                      # -> data/one_rural_car.detections.csv
    python detect_video.py data/one_rural_car.mp4 --conf 0.1 --out d.csv
    python detect_video.py visdrone_data/sequences/uav0000317_02945_s --fps 30   # a folder of frames (sorted .jpg)
"""
import argparse
import ast
import csv
import glob
import os
import time

import cv2
import numpy as np
import onnxruntime as ort

MODEL = "models/yolo26s_visdrone_640.onnx"
MODEL_URL = "https://huggingface.co/betty0/uav-traffic-vision/resolve/main/yolo26s_visdrone_640.onnx"
FIELDS = ["frame", "time_s", "cls", "name", "score", "x1", "y1", "x2", "y2"]


def letterbox(img, size):
    """Resize keeping the aspect ratio and pad to size x size with gray (114), as in training.
    Returns the padded image and (scale, pad_x, pad_y) to map boxes back."""
    h, w = img.shape[:2]
    s = min(size / h, size / w)
    nw, nh = round(w * s), round(h * s)
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, (s, px, py)


class Detector:
    def __init__(self, path=MODEL):
        if not os.path.exists(path):
            raise SystemExit(f"model not found: {path}\ndownload it with:\n  mkdir -p models && curl -L -o {path} {MODEL_URL}")
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name, self.size = inp.name, inp.shape[2]
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta["names"])            # {0: 'pedestrian', ..., 3: 'car', ...}

    def __call__(self, bgr, conf):
        """Detections of one BGR frame as an array of rows (cls, score, x1, y1, x2, y2), original pixels."""
        img, (s, px, py) = letterbox(bgr, self.size)
        x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0     # BGR -> RGB, NCHW, [0, 1]
        out = self.sess.run(None, {self.input_name: x})[0][0]                       # (300, 6): x1 y1 x2 y2 score cls
        out = out[out[:, 4] >= conf]
        boxes = (out[:, :4] - [px, py, px, py]) / s
        return np.column_stack([out[:, 5], out[:, 4], boxes])


def read_video(cap):
    """The frames of an opened video, one by one."""
    while True:
        ok, img = cap.read()
        if not ok:
            cap.release()
            return
        yield img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--conf", type=float, default=0.05, help="lowest score kept (filter more later)")
    ap.add_argument("--out", help="output CSV (default: <video>.detections.csv)")
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate for the time column, for a folder of frames")
    args = ap.parse_args()
    out_path = args.out or os.path.splitext(args.video.rstrip("/"))[0] + ".detections.csv"

    det = Detector(args.model)
    if os.path.isdir(args.video):                   # a folder of frames, read in sorted order
        files = sorted(glob.glob(os.path.join(args.video, "*.jpg")))
        frames = (cv2.imread(f) for f in files)
        fps, n_frames = args.fps, len(files)
    else:
        cap = cv2.VideoCapture(args.video)
        frames = read_video(cap)
        fps, n_frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    times, n_det = [], 0
    tmp = out_path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        k = 0
        for img in frames:
            t0 = time.perf_counter()
            rows = det(img, args.conf)
            times.append(time.perf_counter() - t0)
            for c, sc, x1, y1, x2, y2 in rows:
                w.writerow([k, f"{k / fps:.4f}", int(c), det.names[int(c)], f"{sc:.4f}",
                            f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}"])
            n_det += len(rows)
            k += 1
            if k % 100 == 0:
                print(f"  frame {k}/{n_frames}  ({1000 * np.mean(times):.0f} ms/frame)", flush=True)
    os.replace(tmp, out_path)
    print(f"wrote {out_path}: {n_det} detections in {k} frames, score >= {args.conf}")
    print(f"detector time on this computer (CPU, ONNX Runtime): {1000 * np.mean(times):.1f} ms/frame mean, "
          f"{1000 * np.median(times):.1f} ms median")


if __name__ == "__main__":
    main()
