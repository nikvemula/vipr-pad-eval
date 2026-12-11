# Evaluating a color-texture face presentation-attack detector on a 42-image dataset

Course project, VIPR 4602 (Live Face Presentation Attack). Author: Nikhita Vemula.

This repository contains my evaluation code for the color-texture presentation-attack detector of
Depedri and Brugnera. It does **not** contain their code or their images.

## What is mine and what is reused

| Part | Source |
|---|---|
| Feature extraction (YCbCr/HSV, LBP, CoALBP, LPQ, 33,792-D descriptor), Haar-cascade face detection, blink check, `main.py`, `model.sav`, the 42 images, `data1.pickle` | **Reused unchanged** from https://github.com/KevinDepedri/Face-Spoofing-Detection-Using-Colour-Texture-Analysis (no license file; not redistributed here) |
| `pad_common.py`, `eval_experiment.py`, `baseline_experiment.py`, `results_figs.py`, `make_figures.py`, `ablation_experiment.py`, `demo_outputs.py`, `recompute_features.py`, `run_all.sh`, `workflow.dot` | **Written by me for this project** |
| Grayscale and color LBP baselines (own NumPy implementation of standard 8-neighbour, radius-1 LBP) | **Written by me** |

## Setup

```bash
git clone https://github.com/KevinDepedri/Face-Spoofing-Detection-Using-Colour-Texture-Analysis repo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
./run_all.sh repo                    # about 2 minutes on a laptop CPU
./run_all.sh repo --check-features   # additionally re-extract all 42 descriptors (about 5 minutes)
```

All outputs go to `results/`. Random seed is 42 everywhere; leave-one-out has no randomness.

| Output | Report location |
|---|---|
| `eval_results.json` | Table 6 (resubstitution vs. 5-fold vs. leave-one-out) |
| `baseline_results.json` | Table 3 (baselines) |
| `results_table.json` | Tables 4 and 5 (leave-one-out and 5-fold with intervals, repeated 5-fold, McNemar tests) |
| `ablation_results.json` | Table 7 (component and channel ablation) |
| `oof_predictions.csv` | Per-image leave-one-out scores and predictions (Tables 4, 8) |
| `fig_roc_loo.png`, `fig_confusion_all_loo.png` | Figures 4, 5 |
| `fig_class_distribution.png`, `fig_sample_images.png`, `fig_accuracy_comparison.png` | Figures 2, 3, 6 |
| `fig_workflow.png` (source: `workflow.dot`) | Figure 1 |
| `fig_demo_outputs.png`, `fig_demo_shipped.png`, `demo_log.txt` | Section 4.12, Figures 7, 8 |
| `feature_check.npz` (optional) | Check that cached features equal re-extracted features (Section 3.11) |

## Expected key results (full pipeline, 42 images, Fake = positive class)

| Protocol | Accuracy | APCER | BPCER | ACER |
|---|---|---|---|---|
| Resubstitution (train = test) | 100.0% | 0.0% | 0.0% | 0.0% |
| Stratified 5-fold (seed 42) | 92.9% | 0.0% | 12.0% | 6.0% |
| Leave-one-out | 95.2% | 0.0% | 8.0% | 4.0% |

## Limitations (read before citing any number)

* 42 images, apparently one person in both classes, one capture session: results say nothing about unseen
  people, devices or attack materials.
* No held-out test set exists. Cross-validation reuses the same 42 images.
* The repository's `SVM_trainer.py` contains a malformed call (`final_function(imgpath,,`) and cannot run as published, so the
  cached `data1.pickle` is used. `recompute_features.py` shows that re-extraction with the repository's own feature code
  reproduces every cached row exactly.
* The live webcam and blink-check path of `main.py` needs a webcam and `dlib`; it was not run for this project.

## AI disclosure

Generative AI (Claude, Anthropic) was used to help find literature, edit report text and help write these scripts.
I ran all code and checked the outputs.
