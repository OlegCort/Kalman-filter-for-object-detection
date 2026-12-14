# Kalman filtering as recursive least squares

Linear Kalman filters for target tracking, written in NumPy, with our own Householder QR, Cholesky and
triangular solves (no LAPACK factorizations in the filters). Three implementations of the same filter:
conventional, Joseph form, and square root (array form, own QR). Everything is in Jupyter notebooks:

| notebook | what |
|---|---|
| `00_implementation.ipynb` | all our code: own Householder QR, Cholesky, triangular solves; conventional, Joseph-form and square-root KF; constant-velocity model; synthetic data. The other notebooks load it with `%run` |
| `01_correctness.ipynb` | checks on small data with known answers; agreement with a library-only filter (criterion (i)) |
| `02_qr_vs_numpy.ipynb` | own QR vs `numpy.linalg.qr` (LAPACK): accuracy vs condition number, runtime vs size; time per filter step |
| `03_float32_prediction.ipynb` | the float32 prediction check (covariance error vs rho); draws the figures of interim report 2 |

## Install

Python 3.9+ and

```bash
pip install numpy matplotlib jupyter
```

## Run

Open the notebooks in Jupyter and run all cells, or run them all from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace 01_correctness.ipynb 02_qr_vs_numpy.ipynb 03_float32_prediction.ipynb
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
```

Each command runs all code cells of the notebook in order and prints the results in the terminal. It does not
change the notebook file. Plots are not displayed, but `03_float32_prediction.ipynb` still saves the report figures
to `output/pdf/` and `output/png/`. On macOS, IPython may print a message about an "event loop hook"; it is harmless.

## Reproduce the figures of interim report 2

The last section of `03_float32_prediction.ipynb` draws three separate figures, `qr_accuracy`, `qr_runtime` and
`float32_cov_error`, and writes each as a PDF to `output/pdf/` and as a PNG to `output/png/`.

```bash
jupyter nbconvert --to notebook --execute --inplace 03_float32_prediction.ipynb
```

Takes about 20 s. All random data come from fixed seeds (`numpy.random.default_rng(seed)`), so the accuracy and
covariance-error figures are the same on every run, up to rounding differences between NumPy/BLAS builds; the
runtime figure shows wall-clock times and depends on the machine.
