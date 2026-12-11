"""Grayscale LBP baseline and 6-channel color LBP, same classifier and CV protocols as eval_experiment.py.
Usage: python baseline_experiment.py <repo_dir> [out_dir]"""
import sys, os, json
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, cross_val_predict
from pad_common import *

repo = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "results"; os.makedirs(out, exist_ok=True)
names, y, Xg, Xc, Xf = load_features(repo)
print("gray LBP dim", Xg.shape[1], "| color LBP dim", Xc.shape[1])
res = {}
for mname, X in (("gray_LBP", Xg), ("color_LBP_6ch", Xc)):
    for cname, cv in (("stratified_5fold", StratifiedKFold(5, shuffle=True, random_state=SEED)), ("leave_one_out", LeaveOneOut())):
        r = rates(y, cross_val_predict(make_clf(), X, y, cv=cv))
        res[f"{mname}|{cname}"] = r
        print(mname, cname, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in r.items()})
json.dump(res, open(os.path.join(out, "baseline_results.json"), "w"), indent=1)
