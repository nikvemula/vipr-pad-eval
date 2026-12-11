"""Main comparison: 3 models x 2 CV protocols (+ repeated 5-fold), with exact confidence intervals,
ROC curves, confusion matrices and per-image out-of-fold predictions.
Usage: python results_figs.py <repo_dir> [out_dir]"""
import sys, os, json, csv
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import binomtest
from pad_common import *

repo = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "results"; os.makedirs(out, exist_ok=True)
names, y, Xg, Xc, Xf = load_features(repo)
models = {"LBP + SVM": Xg, "Color LBP + SVM": Xc, "Full color-texture + SVM": Xf}
cvs = {"Stratified 5-fold": StratifiedKFold(5, shuffle=True, random_state=SEED), "Leave-one-out": LeaveOneOut()}
res, rocs, scores = {}, {}, {}
for cvn, cv in cvs.items():
    for mn, X in models.items():
        sc = cross_val_predict(make_clf(), X, y, cv=cv, method="decision_function")
        pred = (sc > 0).astype(int)
        r = rates(y, pred)
        r["auc"] = roc_auc_score(y, sc)
        r["acc_ci95"] = clopper_pearson(round(r["acc"] * len(y) / 100), len(y))
        r["bpcer_ci95"] = clopper_pearson(r["fp"], r["fp"] + r["tn"])
        r["apcer_ci95"] = clopper_pearson(r["fn"], r["fn"] + r["tp"])
        r["rejected_real"] = [names[i] for i in np.where((y == 0) & (pred == 1))[0]]
        r["accepted_fake"] = [names[i] for i in np.where((y == 1) & (pred == 0))[0]]
        res[f"{cvn}|{mn}"] = r; rocs[(cvn, mn)] = roc_curve(y, sc); scores[(cvn, mn)] = sc
        print(cvn, "|", mn, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("acc_ci95", "bpcer_ci95", "apcer_ci95")})

# split sensitivity: 20 repeats of stratified 5-fold with different shuffles
rep = {}
for mn, X in models.items():
    accs, acers = [], []
    for k in range(20):
        r = rates(y, cross_val_predict(make_clf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED + k)))
        accs.append(r["acc"]); acers.append(r["acer"])
    rep[mn] = dict(acc_mean=float(np.mean(accs)), acc_sd=float(np.std(accs)), acc_min=float(np.min(accs)), acc_max=float(np.max(accs)),
                   acer_mean=float(np.mean(acers)), acer_sd=float(np.std(acers)))
    print("repeated 5-fold", mn, {k: round(v, 2) for k, v in rep[mn].items()})
# paired comparison: exact McNemar test on images that exactly one of two models gets wrong (leave-one-out)
mc = {}
mn_list = list(models)
for a in range(3):
    for b in range(a + 1, 3):
        pa = (scores[("Leave-one-out", mn_list[a])] > 0).astype(int) != y; pb = (scores[("Leave-one-out", mn_list[b])] > 0).astype(int) != y
        only_a, only_b = int((pa & ~pb).sum()), int((~pa & pb).sum())
        p = 1.0 if only_a + only_b == 0 else binomtest(only_a, only_a + only_b, 0.5).pvalue
        mc[f"{mn_list[a]} vs {mn_list[b]}"] = dict(only_first_wrong=only_a, only_second_wrong=only_b, p_value=float(p))
        print("McNemar (LOO)", mn_list[a], "vs", mn_list[b], mc[f"{mn_list[a]} vs {mn_list[b]}"])
json.dump(dict(results=res, repeated_5fold=rep, mcnemar_loo=mc), open(os.path.join(out, "results_table.json"), "w"), indent=1)

with open(os.path.join(out, "oof_predictions.csv"), "w", newline="") as f:      # per-image out-of-fold output
    w = csv.writer(f); w.writerow(["image", "true_label"] + [f"{m}|loo_score" for m in models] + [f"{m}|loo_pred" for m in models])
    for i, n in enumerate(names):
        s = [scores[("Leave-one-out", m)][i] for m in models]
        w.writerow([n, LABELS[int(y[i])]] + [f"{v:.4f}" for v in s] + [LABELS[int(v > 0)] for v in s])

COL = ["#c0392b", "#2980b9", "#27ae60"]
for cvn, tag in (("Leave-one-out", "loo"), ("Stratified 5-fold", "5fold")):
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    for (mn, _), col in zip(models.items(), COL):
        fpr, tpr, _ = rocs[(cvn, mn)]; ax.plot(fpr, tpr, color=col, lw=2, label=f"{mn} (AUC {res[f'{cvn}|{mn}']['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("False positive rate (Real rejected)"); ax.set_ylabel("True positive rate (Fake caught)")
    ax.set_title(f"ROC, {cvn} CV"); ax.legend(fontsize=7.5, loc="lower right"); plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_roc_{tag}.png")); plt.close()
fig, axs = plt.subplots(1, 3, figsize=(9, 3.1), dpi=150)
for ax, mn in zip(axs, models):
    r = res[f"Leave-one-out|{mn}"]; cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]]); ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Real", "Fake"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Real", "Fake"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(mn, fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(out, "fig_confusion_all_loo.png")); plt.close()
