# Lab 03 - Logistic regression, distributions, and clustering

This lab solves all three tasks in the supplied assignment. The filename contains
`lab_4`, while the heading identifies the assignment as Laboratory 3. The assignment
does not require an Excel workbook.

## Analysis and verification

Run from the repository root in the existing uv environment:

```bash
uv sync --locked
uv run python labs/lab03/cwiczenie3.py
uv run python -m unittest discover -s labs/lab03 -p 'test_*.py'
uv run ruff check labs/lab03
uv run ruff format --check labs/lab03
```

The analysis embeds the two input tables and generates all six clustering
datasets from the assignment. Results are saved in `outputs/`, including model
coefficients and predictions, grouped statistics, DBSCAN sensitivity results,
sorted neighbour distances, and point assignments for all three clustering
variants. The checks independently solve the logistic score equations, expand the
grouped data into observations, and check cluster geometry and assignments.

## Report and submission

With TeX Live and latexmk installed, run:

```bash
uv run python labs/lab03/package_submission.py
```

This regenerates the analysis, builds `outputs/sprawozdanie.pdf`, and creates
`submission/cw3_275462_275486.zip`. Its root contains `cwiczenie3.py` and
`sprawozdanie.pdf`, with modification timestamps in Europe/Warsaw local time.
The extracted analysis runs independently with this project's Python dependencies.

For Overleaf, upload `report/main.tex`, `report/author.example.tex`,
`report/results.tex`, `report/images/`, and `report/tables/`, retaining their directory
structure. Select `main.tex` with pdfLaTeX. The figures and tables are ready to use.
