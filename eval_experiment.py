"""Evaluate the repository's full color-texture pipeline without data leakage.
Compares resubstitution (train = test, how the repository trains) with stratified 5-fold and leave-one-out CV.
Usage: python eval_experiment.py <repo_dir> [out_dir]"""
import sys, os, json
from sklearn.model_selection import StratifiedKFold, LeaveOneOut, cross_val_predict
from sklearn.metrics import precision_score, recall_score, f1_score
from pad_common import *

repo = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "results"; os.makedirs(out, exist_ok=True)
names, y, Xg, Xc, X = load_features(repo)
print("X:", X.shape, "Real:", int((y == 0).sum()), "Fake:", int((y == 1).sum()))
res = {}
clf = make_clf().fit(X, y)
pr = clf.predict(X)
res["resubstitution"] = rates(y, pr)
for name, cv in (("stratified_5fold", StratifiedKFold(5, shuffle=True, random_state=SEED)), ("leave_one_out", LeaveOneOut())):
    pred = cross_val_predict(make_clf(), X, y, cv=cv)
    r = rates(y, pred)
    r.update(precision=100 * precision_score(y, pred), recall=100 * recall_score(y, pred), f1=100 * f1_score(y, pred))
    r["acc_ci95"] = clopper_pearson(round(r["acc"] * len(y) / 100), len(y))
    res[name] = r
for k, v in res.items():
    print(k, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in v.items()})
json.dump(res, open(os.path.join(out, "eval_results.json"), "w"), indent=1)
