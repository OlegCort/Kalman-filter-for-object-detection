# Kalman filtering as recursive least squares

Linear Kalman filters for target tracking, written in NumPy, with our own Householder QR, Cholesky and
triangular solves (no LAPACK factorizations in the filters). Three implementations of the same filter:
conventional, Joseph form, and square root (array form, own QR). Everything is in Jupyter notebooks:

| notebook | what |
|---|---|
| `00_implementation.ipynb` | all our code: own Householder QR, Cholesky, triangular solves; conventional, Joseph-form and square-root KF; constant-velocity model; synthetic data. The other notebooks load it with `%run` |
| `01_correctness.ipynb` | checks on small data with known answers; agreement with a library-only filter (criterion (i)) |
| `02_qr_vs_numpy.ipynb` | own QR vs `numpy.linalg.qr` (LAPACK): accuracy vs condition number, runtime vs size; time per filter step |
| `03_float32_prediction.ipynb` | the float32 prediction check (covariance error vs rho); draws Fig. 1 of interim report 2 |
| `04_demo_video.ipynb` | demonstration: the square-root KF tracks a target in drone video through missed detections; renders videos to `output/demo/` |

## Install

Python 3.9+ and

```bash
pip install numpy matplotlib jupyter
pip install Pillow         # only for the demo video, which also needs the ffmpeg binary
```

## Run

Open the notebooks in Jupyter and run all cells, or run them all from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_correctness.ipynb 02_qr_vs_numpy.ipynb 03_float32_prediction.ipynb
```

The notebooks are saved with their outputs, so they can also be read without running them. Together they print
every number quoted in interim report 2.

## Reproduce the figure of interim report 2

The last section of `03_float32_prediction.ipynb` draws the figure and writes `output/report2_fig.pdf` (and `.png`):

```bash
jupyter nbconvert --to notebook --execute --inplace 03_float32_prediction.ipynb
```

Takes about 20 s. All random data come from fixed seeds (`numpy.random.default_rng(seed)`), so panels (a) and
(c) are reproduced exactly; panel (b) shows wall-clock times and depends on the machine.

## Demo video

`04_demo_video.ipynb` needs the VisDrone validation sets, which are too large for the repository. Download
`VisDrone2019-SOT-val` (Task 3) and `VisDrone2019-MOT-val` (Task 4) from the
[VisDrone-Dataset page](https://github.com/VisDrone/VisDrone-Dataset) and unpack them next to this folder.
Running the notebook takes about a minute and writes two videos, error plots and still frames to `output/demo/`.
