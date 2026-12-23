# Fractional Opdam–Cherednik transform: uncertainty principles and recovery of missing data

Python code for the numerical experiments (Section 5) of

> S. Kalra and A. Poria, *Uncertainty Principles and Stable Recovery of Missing Data for the Fractional Opdam–Cherednik Transform*, submitted.

It reproduces the tables, the figures and the numerical values of Section 5. Theorem, equation and table numbers below refer to the submitted version.

## Requirements
- Python 3.10 or later, on Linux or macOS (the success-rate study starts its workers with `fork`, which Windows does not have; use WSL there).
- The packages in `requirements.txt`. A virtual environment is recommended, because `run_all.sh` runs Python in isolated mode (`-I`), which ignores packages installed with `pip install --user`.
- A LaTeX installation with `pdflatex` and `amsmath`/`amssymb`, used by Matplotlib's `pgf` backend to typeset the figures.
- `cvxpy` (with its Clarabel solver) is needed only for the interior-point check in `exp_recovery_v2.py`. Without it, that check is skipped.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running everything
```bash
bash run_all.sh
```
Data, logs and figures are written to `out/`, and the console output of each script to `out/logs/`. The full run can take more than an hour. The slowest part is the success-rate study in `exp_recovery_v2.py`, which uses four worker processes.

## Reproducing each figure
Run these from the top folder of the repository, after `mkdir -p out`.

| Figure | File in `out/` | Scripts to run, in this order |
|---|---|---|
| 1. Poorly seen band and extremal signal | `fig1_blindzone.pdf` | steps A–D |
| 2. Optimal localised Plancherel constants | `fig2_Kconst.pdf` | steps A–D |
| 3. Recovery of missing data on a gap | `fig3_gap.pdf` | steps A–D |
| 4. Recovery from a missing fractional band | `fig4_band.pdf` | steps A–D |
| 5. Recovery from sparse errors | `fig5_sparse.pdf` | steps A–D |
| 6. Dependence on the angle and the gap (3D) | `fig6_3d.pdf` | step E only |

```bash
python3 src/expB.py out out              # A: data for Fig. 2
python3 src/general_kernel.py out out    # B: data for Fig. 2(c)
python3 src/exp_recovery_v2.py out out   # C: data for Figs. 3, 4 and 5 (slow)
python3 src/make_figures_v3.py out out   # D: draws Figs. 1-5
python3 src/make_fig6.py out             # E: computes and draws Fig. 6
```
Figures 1–5 are drawn by one script, so it needs the output of A, B and C even if only one of them is wanted. The data of Figure 1 are computed inside `make_figures_v3.py`.

## Reproducing the tables and the values in the text
| Paper | Script(s) |
|---|---|
| §5.1: residual of the kernel equation, Plancherel and Opdam formulas | `validate.py` |
| §5.1: defect identity (Theorem 3.4) and exact constants (Theorems 3.8 and 3.10) for four pairs (α,β) | `general_kernel.py` |
| §5.1: grid values of the kernel bound M_{α,β} in (2.21) | `global_kernel_bound.py` |
| §5.2, Table 1: K_opt | `sl_onesided.py` (Theorem 3.10 for [0,t], closed form for [−t/2,t/2]) |
| §5.2, Table 1: explicit bounds K(T) of Theorem 3.6 | `expB.py` |
| §5.2, Table 2: other parameters | `general_kernel.py`; `kopt_general.py` is an independent check |
| §5.2: asymptotics of Theorem 3.11 and the constant d_{α,β} in (3.10) | `check_asym.py` (needs `general_kernel.py` first), `check_d.py` |
| §5.2: translated intervals and sets that meet both half-lines (Problem 2) | `check_prob2.py` |
| §5.3, Table 3: continuous δ and κ | `continuous_constants.py` |
| §5.3: Papoulis–Gerchberg iteration, least squares | `exp_recovery_v2.py` |
| §5.3: sharp rate and worst-case noise (Theorem 4.1) | `exp_round2.py` |
| §5.4: missing band; continuous d_θ(T,Ω) and K_opt(T) | `exp_recovery_v2.py`; `exp_round2.py` |
| §5.5: weighted L¹ recovery, interior-point check, success rates | `exp_recovery_v2.py` |
| §5.6: values quoted for Figure 6 | `make_fig6.py` |

`exact_kernel.py` is a further check of K_opt by direct discretisation of the kernel. It uses a fixed number of nodes, so only its values for short intervals (t ≤ 8) are meaningful; for long intervals use `sl_onesided.py`.

Shared modules: `froc.py` has the closed-form kernels for (α,β) = (1/2,−1/2), and `jacobi_general.py` has the Jacobi functions, the Harish-Chandra c-function and the Plancherel density for general (α,β).

## Reproducibility
The random quantities come from NumPy's PCG64 generator with seed 20261207, drawn in the order of the experiments. The comparison with random noise in §5.3 uses seed 91209. The last printed digits can differ slightly between BLAS/LAPACK builds, and quantities at round-off level vary from run to run.

## License
MIT, see [LICENSE](LICENSE).
