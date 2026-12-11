"""Figures 2, 3 and 6 of the report: class distribution, sample images, accuracy vs. evaluation protocol.
Usage: python make_figures.py <repo_dir> [out_dir]   (run results_figs.py / eval_experiment.py first)"""
import sys, os, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from pad_common import *

repo = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "results"; os.makedirs(out, exist_ok=True)
table = image_table(repo); y = np.array([l for _, _, l in table])

fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=200)       # Figure 2
bars = ax.bar(["Real (True)", "Fake (Attack)"], [int((y == 0).sum()), int((y == 1).sum())], color=["#27ae60", "#c0392b"], width=0.55)
for b in bars: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, int(b.get_height()), ha="center", fontweight="bold")
ax.set_ylabel("Number of images"); ax.set_ylim(0, 30); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Class distribution (n = 42)", fontsize=10); plt.tight_layout(); plt.savefig(os.path.join(out, "fig_class_distribution.png")); plt.close()

fig, axs = plt.subplots(2, 3, figsize=(5.4, 3.9), dpi=200)  # Figure 3
for row, lab in enumerate((0, 1)):
    sel = [t for t in table if t[2] == lab][:3]
    for ax, (path, name, _) in zip(axs[row], sel):
        ax.imshow(Image.open(path).convert("RGB")); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(name, fontsize=7)
    axs[row][0].set_ylabel("Real" if lab == 0 else "Fake (attack)", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(out, "fig_sample_images.png")); plt.close()

ev = json.load(open(os.path.join(out, "eval_results.json")))   # Figure 6
vals = [ev["resubstitution"]["acc"], ev["stratified_5fold"]["acc"], ev["leave_one_out"]["acc"]]
cis = [(100.0, 100.0), tuple(ev["stratified_5fold"]["acc_ci95"]), tuple(ev["leave_one_out"]["acc_ci95"])]
err = np.array([[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]])
fig, ax = plt.subplots(figsize=(4.8, 3.4), dpi=200)
bars = ax.bar(["Resubstitution\n(train = test)", "Stratified\n5-fold CV", "Leave-one-out\nCV"], vals, yerr=err, capsize=5, color=["#c0392b", "#2980b9", "#27ae60"], width=0.55)
for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width() / 2 + 0.05, 62, f"{v:.1f}%", ha="center", color="white", fontweight="bold")
ax.set_ylim(60, 101); ax.set_ylabel("Accuracy (%)"); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Full pipeline: accuracy by evaluation protocol\n(bars: exact 95% CI; none for train = test, which is not out-of-sample)", fontsize=8.5); plt.tight_layout()
plt.savefig(os.path.join(out, "fig_accuracy_comparison.png")); plt.close()
print("figures written to", out)
