# Reproducing the Study

Python 3.10+ (tested with Python 3.12 and 3.13) and TeX Live (`pdflatex` + `latexmk` + `bibtex`) are required to reproduce all numerical experiments, figures, tables, and the compiled working paper.

## 1. Environment Setup

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-build-isolation
make test
```

## 2. Data Provenance (`scripts/fetch_data.py`)

```sh
python scripts/fetch_data.py
```

`scripts/fetch_data.py` performs two verified steps:
1. Validates the International Stroke Trial (IST v2) files in `data_raw/ist/` against the SHA-256 checksums in `data_raw/ist/manifest.json` (downloading from Edinburgh DataShare if absent, DOI `10.7488/ds/104`, ODC-By license).
2. Clones `https://github.com/vnleonenko/Multiagent_ARI` into `vendor/Multiagent_ARI`, checks out the pinned commit `01288b578a97e76cf30acfbb422ee6bdc4ee72a6`, and copies `data/synthetic_sample_4000/people.txt` to `data_raw/ari_people.txt`.

## 3. Fast Deterministic Verification

```sh
OMP_NUM_THREADS=1 python scripts/verify_reproduction.py
```

This independently recomputes one sample ($n = 1{,}000$, replication `0`) from each of the five Monte Carlo scenarios, the primary Gradient Boosted IST cross-fit, and one $4 \times 5$-replicate `Multiagent_ARI` scenario (when `data_raw/ari_people.txt` is present), verifying numerical agreement against saved artifacts to `rtol = 1e-10`.

## 4. Full Computational Pipeline

```sh
# Monte Carlo benchmarks & Theorem 1 orthogonality ablation
python scripts/run_monte_carlo.py --stage pilot --reps 50 --n 500
python scripts/run_monte_carlo.py --stage final --reps 500 --n 500 1000 2000
python scripts/run_monte_carlo.py --stage sensitivity --reps 100 --n 1000 --learner boost
python scripts/run_overlap_ablation.py --jobs 4
python scripts/run_hte_mc.py
python scripts/summarize_mc.py

# International Stroke Trial (N = 19,435 + 50 repeated splits)
python scripts/run_ist.py

# Multiagent_ARI agent-based simulation ensemble (requires data_raw/ari_people.txt)
python scripts/run_ari.py --stage pilot365 --n 20 --reps 3 --increment .1 .2 .3 --horizon 365
python scripts/run_ari.py --stage final --n 200 --reps 5 --increment .2 --horizon 365
python scripts/run_ari.py --stage sensitivity --n 30 --reps 5 --increment .1 .3 --horizon 365
python scripts/run_ari.py --stage sensitivity --n 30 --reps 5 --increment .2 --coupling independent --horizon 365
python scripts/analyze_ari.py
python scripts/run_ari_estimated_propensity.py

# Figures, GitHub visual showcase, notebooks, and working paper PDF
make figures
make visuals
make notebooks
make paper
```

## 5. Build Targets

- `make test`: Run all unit, identity, artifact, visual-media, notebook, and paper-integrity tests.
- `make figures`: Regenerate all 8 English static figures (`figures/`) and auto-generated LaTeX macros/tables (`paper/en/generated/`).
- `make visuals`: Regenerate the hero pipeline diagram (`figures/media/pipeline_diagram.png`) and 4 animated GIFs (`figures/media/*.gif`).
- `make notebooks`: Re-execute all 3 illustrated English Jupyter notebooks (`notebooks/01..03_*.ipynb`) with inline PNG outputs.
- `make paper`: Compile `paper/en/main.tex` via `pdflatex` + `bibtex` into `paper/dml_factorial_overlap.pdf` and `output/pdf/dml_factorial_overlap.pdf`.
- `make ablation`: Re-run the $2{,}750$-replication Theorem 1 orthogonality ablation (`--overwrite`).
