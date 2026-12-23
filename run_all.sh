#!/usr/bin/env bash
# Reproduces every number, table and figure of Section 5 of the paper.
# Usage: bash run_all.sh            (outputs in ./out, logs in ./out/logs)
set -euo pipefail
cd "$(dirname "$0")"
OUT=out; mkdir -p "$OUT/logs"
run() { echo "== $1"; local t0=$SECONDS; python3 -I "src/$1" "$OUT" "$OUT" 2>&1 | tee "$OUT/logs/${1%.py}.log"; echo "   $((SECONDS-t0)) s"; }
# --- validation of the formulas (Section 5.1)
run validate.py            # kernel ODE residual, Plancherel/Opdam formula, ||Hf||^2 vs ||f||^2
run general_kernel.py      # defect identity for 4 parameter pairs; exact constants (Theorems 3.8, 3.10); general_kernel.pkl
run check_asym.py          # asymptotics of Theorem 3.11 against general_kernel.pkl
run check_d.py             # d_{alpha,beta} of (3.10) against the first zero of phi_mu(R)
run kopt_general.py        # K_opt for general (alpha,beta) via the cross form (Table 2)
run global_kernel_bound.py # grid values of k A dnu/dmu, the quantity M_{alpha,beta} in (2.21)
run check_prob2.py         # sets meeting both half-lines (Problem 2, Section 5.2)
# --- optimal constants (Tables 1 and 3)
run exact_kernel.py        # independent check of K_opt, meaningful for t <= 8 only
run sl_onesided.py         # K_opt in Table 1
run expB.py                # explicit bounds in Table 1; data for Figure 2
run continuous_constants.py  # Table 3 (continuous delta, kappa)
# --- recovery experiments (Sections 5.3-5.5)
run exp_recovery_v2.py     # Papoulis-Gerchberg, least squares, weighted L1, success rates
run exp_round2.py          # sharp-rate / worst-noise checks; missing-band constants
# --- figures
run make_figures_v3.py     # Figures 1-5
echo "== make_fig6.py"; python3 -I src/make_fig6.py "$OUT" 2>&1 | tee "$OUT/logs/make_fig6.log"   # Figure 6
echo "done: see $OUT/ and $OUT/logs/"
