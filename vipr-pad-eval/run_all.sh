#!/usr/bin/env bash
# Reproduce every number and figure of the report.
# Usage: ./run_all.sh <path-to-cloned-repository> [--check-features]
#   --check-features also re-extracts all 42 descriptors with the repository's own code (about 5 minutes)
set -euo pipefail
REPO="${1:?usage: ./run_all.sh <path-to-cloned-repository> [--check-features]}"
OUT=results; mkdir -p "$OUT"
python eval_experiment.py     "$REPO" "$OUT"   # Table 6: resubstitution vs 5-fold vs leave-one-out
python baseline_experiment.py "$REPO" "$OUT"   # Table 3: grayscale LBP baseline and color LBP
python results_figs.py        "$REPO" "$OUT"   # Tables 4, 5; Figures 4, 5; confidence intervals; per-image predictions
python ablation_experiment.py "$REPO" "$OUT"   # Table 7: component ablation
python make_figures.py        "$REPO" "$OUT"   # Figures 2, 3, 6
python demo_outputs.py        "$REPO" "$OUT"   # Section 4.12: representative outputs and shipped-model run (about 1 minute)
if [ "${2:-}" = "--check-features" ]; then python recompute_features.py "$REPO" "$OUT/feature_check.npz"; fi
echo "Done. See $OUT/"
