"""Representative outputs for the working demonstration (Section 4.12 of the report).
Part A: per-image out-of-fold predictions of the full pipeline (from results_figs.py).
Part B: the repository's shipped model (model.sav) applied with the repository's own feature code to its three
        stored demo images - the same path main.py follows after the blink check.
Usage: python demo_outputs.py <repo_dir> [out_dir]   (Part B needs ~15 s per image)"""
import sys, os, io, csv, pickle, contextlib, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
repo = os.path.abspath(sys.argv[1]); out = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "results"); os.makedirs(out, exist_ok=True)
from pad_common import image_table

# ---- Part A
rows = list(csv.DictReader(open(os.path.join(out, "oof_predictions.csv"))))
path_of = {n: p for p, n, _ in image_table(repo)}
col = "Full color-texture + SVM|loo_score"
for r in rows: r["s"] = float(r[col]); r["t"] = r["true_label"]
real = sorted([r for r in rows if r["t"] == "Real"], key=lambda r: r["s"]); fake = sorted([r for r in rows if r["t"] == "Fake"], key=lambda r: r["s"])
correct_real = [r for r in real if r["s"] < 0]; correct_fake = [r for r in fake if r["s"] > 0]
errors = [r for r in real if r["s"] > 0]
pick = [correct_real[0], correct_real[-1], correct_fake[-1], correct_fake[0]]                 # most / least confident correct
other = [r for r in real if r["image"] in ("true21.jpg", "true17.jpg")]                         # rejected only by other models
pick += errors[:2] + other[:2]
fig, axs = plt.subplots(2, 4, figsize=(8.4, 6.0), dpi=200)
for ax, r in zip(axs.ravel(), pick):
    pred = "Fake" if r["s"] > 0 else "Real"; ok = pred == r["t"]
    ax.imshow(Image.open(path_of[r["image"]]).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_edgecolor("#27ae60" if ok else "#c0392b"); s.set_linewidth(3)
    ax.set_title(f"{r['image']}\ntrue {r['t']} | pred {pred}\nscore {r['s']:+.2f}", fontsize=7.5, color="#1b6e3c" if ok else "#a93226")
plt.tight_layout(h_pad=3.6); plt.savefig(os.path.join(out, "fig_demo_outputs.png")); plt.close()

# ---- Part B
sys.path.insert(0, repo); os.chdir(repo)
import full_histogram as fh
warnings.simplefilter("ignore")
model = pickle.load(open("model.sav", "rb"))
log, tiles = [], []
for name in ("face_detected_true.jpg", "face_detected_fake.jpg", "face_detected.jpg"):
    with contextlib.redirect_stdout(io.StringIO()):
        feat = fh.final_function(name, False, False, False)
    pred = int(model.predict(feat.reshape(1, -1))[0]); score = float(model.decision_function(feat.reshape(1, -1))[0])
    label = ["True", "Fake"][pred]
    log.append(f"{name:26s} descriptor {feat.shape[0]}-D | The face detected is: {label} (decision score {score:+.2f})"); tiles.append((name, label, score))
open(os.path.join(out, "demo_log.txt"), "w").write("\n".join(log) + "\n"); print("\n".join(log))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), dpi=200)
for ax, (n, lab, sc) in zip(axs, tiles):
    ax.imshow(Image.open(n).convert("RGB")); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{n}\npredicted: {lab} ({sc:+.2f})", fontsize=7.5)
plt.tight_layout(); plt.savefig(os.path.join(out, "fig_demo_shipped.png")); plt.close()
