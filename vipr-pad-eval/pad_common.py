"""Shared helpers for the VIPR 4602 presentation-attack-detection (PAD) evaluation.

The dataset and the 33,792-D color-texture features come from the public repository of
Depedri and Brugnera (KevinDepedri/Face-Spoofing-Detection-Using-Colour-Texture-Analysis).
Image order is the case-insensitive alphabetical order (True class first, then Fake).
recompute_features.py verifies that this is exactly the row order of the repository's data1.pickle.
"""
import os, pickle
import numpy as np
import cv2
from scipy.stats import beta
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
LABELS = {0: "Real", 1: "Fake"}          # Fake (attack) is the positive class


def image_table(repo):
    """[(path, filename, label)] with label 0 = Real ('True' folder), 1 = Fake."""
    rows = []
    for cat, label in (("True", 0), ("Fake", 1)):
        d = os.path.join(repo, "images dataset", cat)
        for f in sorted(os.listdir(d), key=str.lower):
            rows.append((os.path.join(d, f), f, label))
    return rows


def lbp_hist(ch):
    """Standard 8-neighbour, radius-1 LBP; 256-bin normalised histogram (own implementation)."""
    c = ch[1:-1, 1:-1].astype(np.int32)
    code = np.zeros_like(c)
    h, w = ch.shape
    for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        nb = ch[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx].astype(np.int32)
        code |= ((nb >= c).astype(np.int32) << k)
    hist = np.bincount(code.ravel(), minlength=256).astype(float)
    return hist / hist.sum()


def load_features(repo):
    """Return names, y, and the three feature matrices (gray LBP, 6-channel color LBP, full pipeline)."""
    table = image_table(repo)
    names = [n for _, n, _ in table]
    y = np.array([l for _, _, l in table])
    Xg, Xc = [], []
    for path, _, _ in table:
        bgr = cv2.imread(path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        chans = list(cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb))) + list(cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)))
        Xg.append(lbp_hist(gray))
        Xc.append(np.concatenate([lbp_hist(c) for c in chans]))
    data = pickle.load(open(os.path.join(repo, "data1.pickle"), "rb"))
    Xf = np.array([d[0] for d in data], float)
    yf = np.array([d[1] for d in data])
    assert (yf == y).all(), "label order of data1.pickle differs from the image order"
    return names, y, np.array(Xg), np.array(Xc), Xf


def make_clf():
    """Pipeline used for every model: standardise, then linear SVM with the repository's settings (C=100)."""
    return make_pipeline(StandardScaler(), LinearSVC(C=100.0, random_state=SEED, dual=False, max_iter=20000))


def rates(y, pred):
    """APCER (Fake accepted as Real), BPCER (Real rejected as Fake), ACER and accuracy, in percent."""
    tp = int(((y == 1) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    apcer = 100 * fn / (fn + tp); bpcer = 100 * fp / (fp + tn)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, apcer=apcer, bpcer=bpcer, acer=(apcer + bpcer) / 2,
                acc=100 * (tp + tn) / len(y))


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided binomial confidence interval (in percent)."""
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return 100 * lo, 100 * hi
