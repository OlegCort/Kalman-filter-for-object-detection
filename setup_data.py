"""Download the model and data that are not in git (see .gitignore), so that every notebook runs.

    python setup_data.py              # model + VisDrone sequence + missing detection CSVs
    python setup_data.py --no-detect  # skip running the detector
    python setup_data.py --full-zip   # download the whole VisDrone zip (1.3 GB) instead of only one sequence

What it fetches (files that already exist with the right checksum are skipped):

  models/yolo26s_visdrone_640.onnx           YOLO26s, VisDrone weights, from Hugging Face (36 MB; academic use only)
  data/one_rural_car.mp4                     drone video of one car, from Pexels (12 MB; Pexels license)
  visdrone_data/sequences/uav0000317_02945_s 644 frames  } from VisDrone2019-SOT-val.zip (Google Drive):
  visdrone_data/anotation/uav0000317_02945_s.txt        } only these files are read out of the zip
  visdrone_data/attributes/uav0000317_02945_s_attr.txt  } (about 250 MB), with HTTP range requests
  <video>.detections.csv                     written by detect_video.py (needs the model; about 30 s each)

Not fetched (no public copy): data/one_rural_car.clicks.csv, the hand-clicked ground truth of
05_real_footage.ipynb. Put it in data/ by hand.

Uses only the Python standard library (the detector step also needs requirements.txt).
"""
import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))

MODEL = "models/yolo26s_visdrone_640.onnx"
MODEL_URL = "https://huggingface.co/betty0/uav-traffic-vision/resolve/main/yolo26s_visdrone_640.onnx"
MODEL_SHA256 = "985ac74079c8ed18da7ece617f09017a65fdbb83084ae78b6bdfbb27b8b87522"

VIDEO = "data/one_rural_car.mp4"
VIDEO_PAGE = "https://www.pexels.com/video/a-view-of-a-field-with-a-stream-running-through-it-20335771/"
VIDEO_URL = "https://videos.pexels.com/video-files/20335771/20335771-hd_1080_1920_30fps.mp4"   # the 720x1280 file
VIDEO_SHA256 = "3766ba62dc9274dac6580eaf89b027b40aad175f0deb08463d9cc8f3665b315b"

VISDRONE_ZIP_URL = ("https://drive.usercontent.google.com/download"
                    "?id=18SNAOlCJtApnG2m45ud-1e_OtGYill0D&export=download&confirm=t")  # VisDrone2019-SOT-val.zip
SEQ = "uav0000317_02945_s"
# path in the zip -> path in the repo (the notebooks read "anotation", the zip has "annotations")
ZIP_PREFIX = "VisDrone2019-SOT-val/"
VISDRONE_MAP = {
    f"sequences/{SEQ}/": f"visdrone_data/sequences/{SEQ}/",
    f"annotations/{SEQ}.txt": f"visdrone_data/anotation/{SEQ}.txt",
    f"attributes/{SEQ}_attr.txt": f"visdrone_data/attributes/{SEQ}_attr.txt",
}
VISDRONE_SHA256 = {
    f"visdrone_data/anotation/{SEQ}.txt": "3b5ddba882a8aad4112bcc62622b89dba52ef632a974fe5640ff7d7d9307c365",
    f"visdrone_data/attributes/{SEQ}_attr.txt": "95603ca8293aea1b352bb209f6efba5b606f1921257041949d266ba276858a33",
}
N_FRAMES = 644

# (input, extra args of detect_video.py); output is <input>.detections.csv
DETECTIONS = [
    ("data/one_rural_car.mp4", []),
    (f"visdrone_data/sequences/{SEQ}", ["--fps", "30"]),
]
MANUAL = ["data/one_rural_car.clicks.csv"]
HEADERS = {"User-Agent": "Mozilla/5.0 (setup_data.py)"}    # some hosts refuse urllib's default agent


def path(p):
    return os.path.join(ROOT, p)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    """Stream url to dest (via a .part file), with a progress line."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 2**20:7.1f} / {total / 2**20:.1f} MB", end="", flush=True)
        print()
    os.replace(tmp, dest)


def get_file(rel, url, digest):
    dest = path(rel)
    if os.path.exists(dest) and sha256(dest) == digest:
        print(f"ok      {rel}")
        return
    print(f"get     {rel}  <- {url}")
    download(url, dest)
    if sha256(dest) != digest:
        print(f"WARNING {rel}: checksum differs from the file used in the notebooks (the file at the source changed?)")


class HttpFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests, so zipfile can read single members of a remote zip."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"})) as r:
            if r.status != 206:
                raise OSError("server does not support range requests")
            self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (off, self.pos + off, self.size + off)[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={**HEADERS, "Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def visdrone_ok():
    seq = path(f"visdrone_data/sequences/{SEQ}")
    if not os.path.isdir(seq) or len([f for f in os.listdir(seq) if f.endswith(".jpg")]) != N_FRAMES:
        return False
    return all(os.path.exists(path(p)) and sha256(path(p)) == h for p, h in VISDRONE_SHA256.items())


def extract(zf):
    members = []
    for info in zf.infolist():
        name = info.filename[len(ZIP_PREFIX):] if info.filename.startswith(ZIP_PREFIX) else None
        if name is None or info.is_dir():
            continue
        for src, dst in VISDRONE_MAP.items():
            if name == src or (src.endswith("/") and name.startswith(src)):
                members.append((info, dst + name[len(src):] if src.endswith("/") else dst))
    members.sort(key=lambda m: m[0].header_offset)      # read the zip front to back: few, large range requests
    for k, (info, dst) in enumerate(members, 1):
        os.makedirs(os.path.dirname(path(dst)), exist_ok=True)
        with zf.open(info) as src, open(path(dst), "wb") as out:
            shutil.copyfileobj(src, out)
        print(f"\r  {k} / {len(members)} files", end="", flush=True)
    print()


def get_visdrone(full_zip):
    if visdrone_ok():
        print(f"ok      visdrone_data/ ({SEQ})")
        return
    print(f"get     visdrone_data/ ({SEQ})  <- VisDrone2019-SOT-val.zip (Google Drive)")
    if not full_zip:
        try:
            raw = HttpFile(VISDRONE_ZIP_URL)
            extract(zipfile.ZipFile(io.BufferedReader(raw, 16 << 20)))
        except (OSError, zipfile.BadZipFile) as e:
            print(f"  range requests failed ({e}); downloading the whole zip (1.3 GB)")
            full_zip = True
    if full_zip:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            z = os.path.join(tmp, "VisDrone2019-SOT-val.zip")
            download(VISDRONE_ZIP_URL, z)
            with zipfile.ZipFile(z) as zf:
                extract(zf)
    if not visdrone_ok():
        print("WARNING visdrone_data/: files missing or checksums differ after the download")


def get_detections():
    if not os.path.exists(path(MODEL)):
        print("skip    detections: no model")
        return
    for src, extra in DETECTIONS:
        out = os.path.splitext(src.rstrip("/"))[0] + ".detections.csv"
        if os.path.exists(path(out)):
            print(f"ok      {out}")
        elif not os.path.exists(path(src)):
            print(f"skip    {out}: {src} is missing")
        else:
            print(f"run     detect_video.py {src}")
            subprocess.run([sys.executable, "detect_video.py", src, *extra], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-detect", action="store_true", help="do not run detect_video.py for missing detection CSVs")
    ap.add_argument("--full-zip", action="store_true", help="download the whole VisDrone zip instead of one sequence")
    args = ap.parse_args()

    get_file(MODEL, MODEL_URL, MODEL_SHA256)
    get_file(VIDEO, VIDEO_URL, VIDEO_SHA256)
    get_visdrone(args.full_zip)
    if not args.no_detect:
        get_detections()
    missing = [p for p in MANUAL if not os.path.exists(path(p))]
    if missing:
        print("\nNot downloadable, put by hand (needed by 05_real_footage.ipynb):")
        for p in missing:
            print(f"  {p}")


if __name__ == "__main__":
    main()
