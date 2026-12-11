"""Optional check (about 5 minutes). Recompute the 33,792-D descriptor for every dataset image with the repository's own code
and check that it matches the cached data1.pickle row exactly. Usage: python recompute_features.py <repo_dir> <out.npz>"""
import sys, os, io, pickle, contextlib, numpy as np
from multiprocessing import Pool
repo = os.path.abspath(sys.argv[1]); out = sys.argv[2]
sys.path.insert(0, repo); os.chdir(repo)
import full_histogram as fh
def feat(p):
    with contextlib.redirect_stdout(io.StringIO()):
        return fh.final_function(p, False, False, False)
if __name__ == "__main__":
    files = []
    for cat, lab in (("True", 0), ("Fake", 1)):
        d = os.path.join("images dataset", cat)
        files += [(os.path.join(d, f), lab) for f in sorted(os.listdir(d), key=str.lower)]
    with Pool(2) as pool: F = np.array(pool.map(feat, [f for f, _ in files]))
    data = pickle.load(open("data1.pickle", "rb"))
    X = np.array([s for s, _ in data]); y = np.array([l for _, l in data])
    match = []
    for i, f in enumerate(F):
        dist = np.abs(X - f).sum(1); j = int(dist.argmin()); match.append((j, float(dist[j])))
    print("exact matches:", sum(d == 0 for _, d in match), "of", len(match))
    print("one-to-one:", len(set(j for j, _ in match)) == len(match))
    print("labels agree:", all(y[j] == files[i][1] for i, (j, _) in enumerate(match)))
    np.savez(out, F=F, files=np.array([f for f, _ in files]), labels=np.array([l for _, l in files]), pickle_row=np.array([j for j, _ in match]), dist=np.array([d for _, d in match]))
