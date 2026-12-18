# Kalman filtering as recursive least squares

Linear Kalman filters for target tracking, written in NumPy, with our own Householder QR, Cholesky and
triangular solves (no LAPACK factorizations in the filters). Three implementations of the same filter:
conventional, Joseph form, and square root (array form, own QR). Everything is in Jupyter notebooks:

| notebook | what |
|---|---|
| `00_implementation.ipynb` | all our code: own Householder QR, Cholesky, triangular solves; conventional, Joseph-form and square-root KF; constant-velocity model; synthetic data; a library-only reference filter. The other notebooks load it with `%run` |
| `01_correctness.ipynb` | checks on small data with known answers; agreement with a library-only filter (criterion (i)) |
| `02_qr_vs_numpy.ipynb` | own QR vs `numpy.linalg.qr` (LAPACK): accuracy vs condition number, runtime vs size; time per filter step, max FPS and targets per 33 ms frame; predicted flop count vs measured time |
| `03_float32_prediction.ipynb` | the float32 prediction check: covariance error (full P and position block) vs rho and vs condition number, symmetry error, NEES; draws the figures of interim report 2 |
| `04_edge_resources.ipynb` | time, RAM and storage of the three filters in float32 and float64, against the limits of the target edge device; draws `edge_resources` |
| `05_real_footage.ipynb` | the filters on real drone footage of one car, measured by a pretrained detector (YOLO26s, VisDrone weights): start by a tap, choice of detection by a gate on $R_e$, tuning of $q$ from the detections only; hand-clicked ground truth for the errors only; draws `real_track`, `real_error` and `output/video/real_tracking.mp4`, a simulated 10 s occlusion and a cold start (conventional vs square-root filter, float32 vs float64; draws `real_occlusion_*`, `real_cold_start*`, `output/video/real_occlusion.mp4`), and checks that the detector fits the edge device. Needs `data/one_rural_car.clicks.csv`, `data/one_rural_car.detections.csv` (from `detect_video.py`) and the model (not committed) |
| `06_visdrone_box_model.ipynb` | conventional vs square-root filter, float32 vs float64, on a 7-state box model (centre, area, aspect ratio and velocities; noise matrices from the published SORT tracker) on a busy-street VisDrone2019 sequence, with detections from the same detector: after a cold start the conventional filter in float32 collapses its covariance and loses the target, the square-root filter does not; draws `visdrone_*` and `output/video/visdrone_cold_start.mp4`. Needs `visdrone_data/` and its detections (from `detect_video.py`; not committed) |

## Install

Python 3.9+ and

```bash
pip install -r requirements.txt     # numpy matplotlib jupyter opencv-python onnxruntime
python setup_data.py                # model, video, VisDrone sequence, detection CSVs (not in git); about 1 min
```

`setup_data.py` downloads the detector (`models/yolo26s_visdrone_640.onnx`, from Hugging Face) and the drone video
`data/one_rural_car.mp4` ([Pexels](https://www.pexels.com/video/a-view-of-a-field-with-a-stream-running-through-it-20335771/)),
reads only the sequence `uav0000317_02945_s` out of VisDrone2019-SOT-val.zip on Google Drive (about 250 MB of the 1.3 GB zip) into
`visdrone_data/`, checks the checksums, and runs `detect_video.py` for any missing `*.detections.csv`. Notebooks
00–04 need none of this. `05_real_footage.ipynb` also needs `data/one_rural_car.clicks.csv` (hand-clicked ground
truth), which is in `data/`.

## Run

Open the notebooks in Jupyter and run all cells, or run them all from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_correctness.ipynb 02_qr_vs_numpy.ipynb 03_float32_prediction.ipynb 04_edge_resources.ipynb
```

The notebooks are saved with their outputs, so they can also be read without running them. Together they print
every number quoted in interim report 2.

### Without Jupyter

The notebooks use IPython commands (`%run` to load `00_implementation.ipynb`, `%matplotlib inline`), so plain
`python` cannot run them. The `ipython` command can, without Jupyter Notebook or JupyterLab:

```bash
pip install numpy matplotlib ipython nbformat
ipython 01_correctness.ipynb
ipython 02_qr_vs_numpy.ipynb
ipython 03_float32_prediction.ipynb
ipython 04_edge_resources.ipynb
```

Each command runs all code cells of the notebook in order and prints the results in the terminal. It does not
change the notebook file. Plots are not displayed, but `03_float32_prediction.ipynb` and `04_edge_resources.ipynb`
still save their figures to `output/pdf/` and `output/png/`. On macOS, IPython may print a message about an "event loop hook"; it is harmless.

## Reproduce the figures of interim report 2

The last section of `03_float32_prediction.ipynb` draws four separate figures, `qr_accuracy`, `qr_runtime`,
`float32_cov_error` and `cov_error_vs_kappa` (both for the position block of P), and writes each as a PDF to `output/pdf/` and as a PNG to `output/png/`.

```bash
jupyter nbconvert --to notebook --execute --inplace 03_float32_prediction.ipynb
```

Takes about 20 s. All random data come from fixed seeds (`numpy.random.default_rng(seed)`), so the accuracy and
covariance-error figures are the same on every run, up to rounding differences between NumPy/BLAS builds; the
runtime figure shows wall-clock times and depends on the machine.

## Edge-device resources

`04_edge_resources.ipynb` measures, for each filter in float32 and float64, the time per filter step, the RAM per
tracked object and the size of the code, and draws them against the approximate limits of the target device
(2–4 ARM cores at about 1–1.5 GHz, 256 MB – 1 GB RAM, 8–32 MB onboard flash) in `output/pdf/edge_resources.pdf`
and `output/png/edge_resources.png`. It measures on the machine it runs on, not on the device.

## Detecting the car (measurements for real footage)

`detect_video.py` runs a pretrained detector over every frame of a video and writes every detection,
`frame, time_s, cls, name, score, x1, y1, x2, y2` (original-video pixels), to `<video>.detections.csv`. The detector
is YOLO26s trained on VisDrone2019-DET (drone-view footage), community weights from
[betty0/uav-traffic-vision](https://huggingface.co/betty0/uav-traffic-vision), run as ONNX with `onnxruntime`. We use
the ONNX file, not the `.pt` files: a `.pt` file is a Python pickle and can run code when loaded. The VisDrone
weights are for academic / research use only. `python setup_data.py` downloads the model (36 MB, not committed)
and writes the detection CSVs; to run the detector by hand:

```bash
python detect_video.py data/one_rural_car.mp4      # about 30 s on a laptop CPU
python detect_video.py visdrone_data/sequences/uav0000317_02945_s --fps 30   # a folder of frames
```

## Annotating a video (ground truth for real footage)

`annotate_video.py` shows a video one frame at a time; you click the centre of the object on each frame and it
writes `frame, time_s, x, y, visible` (original-video pixels) to `<video>.clicks.csv`. Needs `opencv-python`.

```bash
python annotate_video.py data/one_rural_car.mp4 --step 3     # every 3rd frame: 30 fps -> 10 fps
```

Controls: left click = centre, next frame; `n` or space = not visible; `b` or backspace = back one frame;
`q` or Esc = save and quit. The CSV is saved after every click and resumed on the next start; `--start FRAME`
starts at a given frame instead. The inset in the
top-left corner is a 4× zoom around the cursor. Videos go in `data/`, which is not committed.

To check the annotation by eye, `review_annotations.py` plays the video with a box at each clicked centre
(space = pause, `d`/`a` = step, `+`/`-` = speed, `q` = quit), or writes the overlay to a video file:

```bash
python review_annotations.py data/one_rural_car.mp4                        # in a window
python review_annotations.py data/one_rural_car.mp4 --save data/review.mp4 # as a video file
```
