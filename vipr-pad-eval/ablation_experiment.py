"""Component ablation on the cached 33,792-D descriptor (no feature re-extraction needed).
Layout (verified in the repository's full_histogram.py): channels in the order Y, Cr, Cb, H, S, V; per channel
LBP over 3x3 regions (9 x 256 = 2304) | CoALBP at three scales (3 x 1024 = 3072) | LPQ (256) = 5632 values.
Usage: python ablation_experiment.py <repo_dir> [out_dir]"""
import sys, os, json
import numpy as np
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, cross_val_predict
from sklearn.metrics import roc_auc_score
from pad_common import *

repo = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "results"; os.makedirs(out, exist_ok=True)
names, y, Xg, Xc, Xf = load_features(repo)
CH, PER = 6, 5632
BLOCK = {"lbp": (0, 2304), "coalbp": (2304, 5376), "lpq": (5376, 5632)}
CHAN = {"Y": 0, "Cr": 1, "Cb": 2, "H": 3, "S": 4, "V": 5}

def cols(channels, parts):
    idx = []
    for c in channels:
        for p in parts:
            a, b = BLOCK[p]; idx += list(range(CHAN[c] * PER + a, CHAN[c] * PER + b))
    return np.array(idx)

ALL, PARTS = list(CHAN), ["lbp", "coalbp", "lpq"]
configs = {
    "Simple LBP, grayscale": Xg, "Simple LBP, six color channels": Xc,
    "Repository descriptors, Y channel only": Xf[:, cols(["Y"], PARTS)],
    "Repository descriptors, YCbCr (Y, Cr, Cb)": Xf[:, cols(["Y", "Cr", "Cb"], PARTS)],
    "Repository descriptors, HSV (H, S, V)": Xf[:, cols(["H", "S", "V"], PARTS)],
    "Repository descriptors, all six channels": Xf,
    "LBP (3x3 regions) only, six channels": Xf[:, cols(ALL, ["lbp"])],
    "CoALBP (three scales) only, six channels": Xf[:, cols(ALL, ["coalbp"])],
    "LPQ only, six channels": Xf[:, cols(ALL, ["lpq"])],
}
assert configs["Repository descriptors, all six channels"].shape[1] == 33792
res = {}
for name, X in configs.items():
    sc = cross_val_predict(make_clf(), X, y, cv=LeaveOneOut(), method="decision_function")
    r = rates(y, (sc > 0).astype(int)); r["auc"] = roc_auc_score(y, sc); r["dim"] = int(X.shape[1])
    r["errors_loo"] = r["fp"] + r["fn"]
    acers, accs = [], []
    for k in range(20):
        rr = rates(y, cross_val_predict(make_clf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED + k)))
        acers.append(rr["acer"]); accs.append(rr["acc"])
    r["rep5_acer_mean"] = float(np.mean(acers)); r["rep5_acer_sd"] = float(np.std(acers)); r["rep5_acc_mean"] = float(np.mean(accs))
    res[name] = r
    print(f"{name:45s} dim {r['dim']:6d} | LOO errors {r['errors_loo']} ACER {r['acer']:.1f} AUC {r['auc']:.3f} | 20x5-fold ACER {r['rep5_acer_mean']:.1f} +- {r['rep5_acer_sd']:.1f}")
json.dump(res, open(os.path.join(out, "ablation_results.json"), "w"), indent=1)
