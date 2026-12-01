# Lab 04 - Frequency-domain analysis

Task 1 covers the discrete Fourier transform of sampled signals, spectral
leakage and Hann windowing, removal of a 50 Hz component, and suppression of
periodic interference in an image using the 2D DFT.

## Analysis

From the repository root:

```bash
uv sync --locked
uv run python labs/lab04/zadanie1.py
uv run ruff check labs/lab04
uv run ruff format --check labs/lab04
```

The analysis generates four PDF figures in `report/images/` and the computed
values in `report/results.tex`. Set `--output-dir` to write the generated files
elsewhere. The embedded JPEG is the original 640 × 640 image stream extracted
from page 3 of the assignment with `pdfimages`. The time signals are generated
from the equations in the assignment.

## Report and submission

With TeX Live and latexmk installed:

```bash
uv run python labs/lab04/package_submission.py
```

The command regenerates the analysis, builds `outputs/sprawozdanie.pdf`, and
creates `submission/cw4_275462_275486.zip`. Its root contains `zadanie1.py` and
`sprawozdanie.pdf`, with modification timestamps in Europe/Warsaw local time.
The extracted script runs with NumPy, Matplotlib, and Pillow. It needs no
separate image or LaTeX installation to generate the figures.

For Overleaf, upload the contents of `report/`, retaining the directory
structure, and select `main.tex` with pdfLaTeX.
