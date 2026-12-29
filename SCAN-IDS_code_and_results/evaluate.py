"""SCAN-IDS experiments. Run one stage at a time:  python evaluate.py --stage NAME
Stages: checks, dt, rf, xgb, lgbm, cat, svm, cnn, cv, ttest, ablation, simple, figures
Results are written to results/."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedKFold,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import SEED, ATTACK_CLASSES, SEVERITY_MAP

DATA, OUT = Path("data/scan_ids.csv"), Path("results")
BYTES = [f"DATA{i}" for i in range(8)]
PACKET = ["ID", "DLC"] + BYTES + ["ECU_code"]
TEMPORAL = ["gap", "gap_mean10", "count_100ms", "repeat_gap"]


def load():
    cache = OUT / "features.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    d = pd.read_csv(DATA)
    d["ID"] = d.CAN_ID.map(lambda s: int(s, 16))
    d[BYTES] = d[BYTES].fillna(-1).astype(int)
    d["ECU_code"] = d.ECU.astype("category").cat.codes
    d["y"] = d.Flag.map({c: i for i, c in enumerate(ATTACK_CLASSES)})
    # causal temporal features: each uses only the current and earlier frames
    t = d.Timestamp_us / 1e6
    d["gap"] = t.groupby(d.ID).diff().fillna(-1)
    d["gap_mean10"] = d.gap.groupby(d.ID).transform(lambda s: s.rolling(10, min_periods=1).mean())
    cnt = np.zeros(len(d))
    for _, idx in d.groupby("ID").indices.items():
        x = t.values[idx]
        cnt[idx] = np.arange(len(x)) - np.searchsorted(x, x - 0.1) + 1
    d["count_100ms"] = cnt
    d["repeat_gap"] = t.groupby([d.ID, d.DLC] + [d[b] for b in BYTES]).diff().fillna(-1)
    d.to_pickle(cache)
    return d


def split(d):
    return train_test_split(np.arange(len(d)), test_size=0.2, stratify=d.y, random_state=SEED)


def make(name):
    if name == "dt":
        return DecisionTreeClassifier(criterion="gini", max_depth=20, class_weight="balanced",
                                      random_state=SEED)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                      class_weight="balanced", random_state=SEED)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                             subsample=0.8, random_state=SEED)
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.1,
                              random_state=SEED, verbose=-1)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=300, depth=8, learning_rate=0.1,
                              random_seed=SEED, verbose=False,
                              snapshot_file="cat.snapshot", snapshot_interval=30,
                              save_snapshot=True)


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, p), precision=pr, recall=rc, macro_f1=f1)


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))
    print(json.dumps(obj, indent=1, default=float)[:3000])


def fit_model(name, d):
    tr, te = split(d)
    m, t0 = make(name), time.time()
    m.fit(d[PACKET].values[tr], d.y.values[tr])
    mins = (time.time() - t0) / 60
    proba = m.predict_proba(d[PACKET].values[te]).astype("float32")
    pred = proba.argmax(1)
    y = d.y.values[te]
    np.save(OUT / f"proba_{name}.npy", proba)
    sev = d.Severity.values
    ysev, psev = sev[te], np.array([SEVERITY_MAP[ATTACK_CLASSES[i]] for i in pred])
    res = metrics(y, pred)
    res.update(train_minutes=mins, severity=metrics(ysev, psev),
               per_class=classification_report(y, pred, target_names=ATTACK_CLASSES,
                                               output_dict=True, zero_division=0))
    save(name, res)
    if name == "xgb":
        import xgboost as xgb
        s = d[PACKET].values[te][np.random.default_rng(SEED).choice(len(te), 2000, replace=False)]
        c = m.get_booster().predict(xgb.DMatrix(s), pred_contribs=True)
        np.save(OUT / "shap.npy", np.abs(c[..., :-1]).mean(axis=(0, 1)))


def forest_predict(X_train, y_train, X_test, batches=8):
    """200-tree forest built 25 trees at a time, so deep forests fit in a few GB of RAM."""
    proba = 0
    for k in range(batches):
        m = make("rf").set_params(n_estimators=25, random_state=SEED + k)
        proba = proba + m.fit(X_train, y_train).predict_proba(X_test)
        del m
    return proba.argmax(1)


def checks(d):
    tr, te = split(d)
    key = d[["ID", "DLC"] + BYTES].astype(str).agg("|".join, axis=1)
    seen = key.iloc[te].isin(set(key.iloc[tr])).values
    res = {"test_frames": len(te), "identical_in_train": int(seen.sum()),
           "identical_pct": 100 * seen.mean(),
           "identical_pct_by_class": {ATTACK_CLASSES[c]: 100 * seen[d.y.values[te] == c].mean()
                                      for c in range(10)}}
    groups = pd.factorize(key)[0]
    g_tr, g_te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(d, d.y, groups))
    m = make("rf").fit(d[PACKET].values[g_tr], d.y.values[g_tr])
    p = m.predict(d[PACKET].values[g_te])
    rep = classification_report(d.y.values[g_te], p, labels=range(10),
                                target_names=ATTACK_CLASSES, output_dict=True, zero_division=0)
    res["group_split"] = {"macro": metrics(d.y.values[g_te], p), "replay": rep["Replay Attack"]}
    res["rows"] = len(d)
    res["unique_ids"] = int(d.ID.nunique())
    res["duration_s"] = d.Timestamp_us.max() / 1e6
    res["class_counts"] = d.Flag.value_counts().to_dict()
    save("checks", res)


def cv(d, model):
    tr, _ = split(d)
    X, y = d[PACKET].values[tr], d.y.values[tr]
    path = OUT / f"cv5_{model}.json"
    done = json.loads(path.read_text()) if path.exists() else []
    t0 = time.time()
    for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)):
        if i < len(done):
            continue
        t1 = time.time()
        done.append(f1_score(y[b], make(model).fit(X[a], y[a]).predict(X[b]), average="macro"))
        path.write_text(json.dumps(done))
        if time.time() - t0 + (time.time() - t1) > 270:
            break
    print(model, done)


def ttest(d):
    """5 x 5-fold CV on a 50,000-frame stratified subsample; Nadeau-Bengio corrected t-test."""
    tr, _ = split(d)
    sub, _ = train_test_split(tr, train_size=50000, stratify=d.y.values[tr], random_state=SEED)
    X, y = d[PACKET].values[sub], d.y.values[sub]
    path = OUT / "ttest_scores.json"
    s = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    for r in range(5):
        for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r).split(X, y)):
            for name in ["rf", "lgbm", "xgb", "dt"]:
                k = f"{name}|{r}|{i}"
                if k in s:
                    continue
                if time.time() - t0 > 240:
                    print("run again:", len(s), "of 100 done")
                    return
                s[k] = f1_score(y[b], make(name).fit(X[a], y[a]).predict(X[b]), average="macro")
                path.write_text(json.dumps(s))
    res = {}
    for other in ["lgbm", "xgb", "dt"]:
        diff = np.array([s[f"rf|{r}|{i}"] - s[f"{other}|{r}|{i}"]
                         for r in range(5) for i in range(5)])
        n = len(diff)
        se = np.sqrt((1 / n + 0.25) * diff.var(ddof=1))
        q = stats.t.ppf(0.975, n - 1) * se
        res[other] = {"mean_diff": diff.mean(), "ci": [diff.mean() - q, diff.mean() + q],
                      "p": 2 * stats.t.sf(abs(diff.mean() / se), n - 1)}
    save("ttest", res)


def ablation(d):
    tr, te = split(d)
    sets = {"all_packet": PACKET, "without_id_ecu": ["DLC"] + BYTES,
            "without_payload": ["ID", "DLC", "ECU_code"], "with_temporal": PACKET + TEMPORAL}
    path = OUT / "ablation.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    for name, cols in sets.items():
        if name in res:
            continue
        if time.time() - t0 > 100:
            print("run again")
            return
        p = forest_predict(d[cols].values[tr], d.y.values[tr], d[cols].values[te])
        res[name] = {"macro_f1": f1_score(d.y.values[te], p, average="macro"),
                     "replay_f1": f1_score(d.y.values[te], p, labels=[3], average=None)[0]}
        path.write_text(json.dumps(res))
    save("ablation", res)


def simple(d):
    """Binary attack detectors fitted on normal training frames only."""
    tr, te = split(d)
    norm = d.iloc[tr][d.y.values[tr] == 0]
    y = (d.y.values[te] != 0).astype(int)

    def entropy(frame):
        out = np.zeros(len(frame))
        for i, row in enumerate(frame[BYTES].values):
            v = row[row >= 0]
            if len(v):
                _, c = np.unique(v, return_counts=True)
                out[i] = -(c / len(v) * np.log2(c / len(v))).sum()
        return out

    preds = {"whitelist": ~np.isin(d.ID.values[te], norm.ID.unique()),
             "frequency": d.count_100ms.values[te] > d.ID.iloc[te].map(
                 norm.groupby("ID").count_100ms.quantile(0.999)).fillna(0).values}
    e = entropy(norm)
    lo, hi = np.quantile(e, [0.005, 0.995])
    et = entropy(d.iloc[te])
    preds["entropy"] = (et < lo) | (et > hi)
    res = {}
    for name, p in preds.items():
        pr, rc, f1, _ = precision_recall_fscore_support(y, p.astype(int), average="binary",
                                                        zero_division=0)
        res[name] = {"precision": pr, "recall": rc, "f1": f1,
                     "replay_recall": p[d.y.values[te] == 3].mean()}
    save("simple", res)


def small_inputs(d):
    """40,000 / 10,000 subsample; rare CAN IDs share one one-hot column; standardized."""
    tr, te = split(d)
    a, _ = train_test_split(tr, train_size=40000, stratify=d.y.values[tr], random_state=SEED)
    b, _ = train_test_split(te, train_size=10000, stratify=d.y.values[te], random_state=SEED)
    counts = d.ID.iloc[a].value_counts()
    keep = sorted(counts[counts >= 20].index)

    def x(idx):
        f = d.iloc[idx]
        ids = f.ID.values[:, None] == np.array(keep)[None, :]
        return np.hstack([f[["DLC"] + BYTES].values, ids, ~ids.any(1, keepdims=True),
                          f.ECU_code.values[:, None] == np.arange(11)[None, :]]).astype(float)

    sc = StandardScaler().fit(x(a))
    return sc.transform(x(a)), d.y.values[a], sc.transform(x(b)), d.y.values[b]


def svm(d):
    Xa, ya, Xb, yb = small_inputs(d)
    m = SVC(C=10, gamma="scale", kernel="rbf", random_state=SEED, cache_size=500).fit(Xa, ya)
    save("svm", metrics(yb, m.predict(Xb)))


def cnn(d):
    """NumPy 1D-CNN: conv(64, k=3) - ReLU - global max pool - dense(128) - softmax, Adam."""
    Xa, ya, Xb, yb = small_inputs(d)
    rng = np.random.default_rng(SEED)
    Xa, Xb = Xa.astype("float32"), Xb.astype("float32")
    init = lambda i, o: (rng.standard_normal((i, o)) * np.sqrt(2 / i)).astype("float32")
    W = [init(3, 64), np.zeros(64, "float32"), init(64, 128), np.zeros(128, "float32"),
         init(128, 10), np.zeros(10, "float32")]
    M, V, step = [0 * w for w in W], [0 * w for w in W], 0

    def forward(x):
        win = np.lib.stride_tricks.sliding_window_view(x, 3, axis=1)
        z = win @ W[0] + W[1]
        a = np.maximum(z, 0)
        arg = a.argmax(1)
        pool = np.take_along_axis(a, arg[:, None, :], 1)[:, 0]
        h = np.maximum(pool @ W[2] + W[3], 0)
        o = h @ W[4] + W[5]
        o = np.exp(o - o.max(1, keepdims=True))
        return win, arg, pool, h, o / o.sum(1, keepdims=True)

    for _ in range(30):
        order = rng.permutation(len(Xa))
        for s in range(0, len(Xa), 256):
            i = order[s:s + 256]
            win, arg, pool, h, p = forward(Xa[i])
            g = p.copy()
            g[np.arange(len(i)), ya[i]] -= 1
            g /= len(i)
            gh = (g @ W[4].T) * (h > 0)
            gp = (gh @ W[2].T) * (pool > 0)
            best = win[np.arange(len(i))[:, None], arg]          # (batch, filters, 3)
            grads = [np.einsum("bfk,bf->kf", best, gp), gp.sum(0), pool.T @ gh, gh.sum(0),
                     h.T @ g, g.sum(0)]
            step += 1
            for k, gr in enumerate(grads):
                M[k] = 0.9 * M[k] + 0.1 * gr
                V[k] = 0.999 * V[k] + 0.001 * gr * gr
                W[k] -= 1e-3 * (M[k] / (1 - 0.9 ** step)) / (
                    np.sqrt(V[k] / (1 - 0.999 ** step)) + 1e-8)
    proba = forward(Xb)[-1]
    np.save(OUT / "proba_cnn.npy", proba)
    np.save(OUT / "y_cnn.npy", yb)
    save("cnn", metrics(yb, proba.argmax(1)))


def figures(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, precision_recall_curve, roc_curve
    plt.rcParams.update({"font.size": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})
    _, te = split(d)
    y = d.y.values[te]
    short = [c.replace(" Attack", "").replace(" Spoofing", " spoof").replace(" Flooding", " flood")
             for c in ATTACK_CLASSES]
    rf_pred = np.load(OUT / "proba_rf.npy").argmax(1)

    def heat(matrix, rows, cols, name, size, fmt="{:.2f}"):
        fig, ax = plt.subplots(figsize=size)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
        ax.set_yticks(range(len(rows)), rows)
        for i in range(len(rows)):
            for j in range(len(cols)):
                ax.text(j, i, fmt.format(matrix[i][j]), ha="center", va="center", fontsize=7,
                        color="white" if matrix[i][j] > 0.6 else "black")
        fig.savefig(OUT / name)
        plt.close(fig)

    heat(confusion_matrix(y, rf_pred, normalize="true"), short, short, "fig4_confusion.png", (5, 4.3))
    order = ["Low", "Medium", "High", "Critical"]
    sev = np.array([SEVERITY_MAP[c] for c in ATTACK_CLASSES])
    heat(confusion_matrix(sev[y], sev[rf_pred], labels=order, normalize="true"), order, order,
         "fig_severity.png", (3.4, 3))
    aucs = {}
    curves = [("Random Forest", "rf"), ("XGBoost", "xgb"), ("LightGBM", "lgbm"),
              ("1D-CNN (10k subsample)", "cnn")]
    for kind, name in [("roc", "fig5_roc.png"), ("pr", "fig6_pr.png")]:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for label, key in curves:
            p = np.load(OUT / f"proba_{key}.npy")
            yt = np.load(OUT / "y_cnn.npy") if key == "cnn" else y
            grid, vals = np.linspace(0, 1, 2001), []
            for c in range(10):
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(yt == c, p[:, c])
                    vals.append(np.interp(grid, fpr, tpr))
                else:
                    pr, rc, _ = precision_recall_curve(yt == c, p[:, c])
                    vals.append(np.interp(grid, rc[::-1], pr[::-1]))
            mean = np.mean(vals, axis=0)
            area = auc(grid, mean)
            aucs.setdefault(key, {})[kind] = area
            ax.plot(grid, mean, label=f"{label} ({area:.3f})", lw=1.2)
        ax.set_xlabel("False positive rate" if kind == "roc" else "Recall")
        ax.set_ylabel("True positive rate" if kind == "roc" else "Precision")
        ax.legend(fontsize=7, loc="lower right" if kind == "roc" else "lower left")
        fig.savefig(OUT / name)
        plt.close(fig)
    shap = np.load(OUT / "shap.npy")
    fig, ax = plt.subplots(figsize=(4.5, 3))
    o = np.argsort(shap)
    ax.barh([PACKET[i].replace("ECU_code", "ECU").replace("ID", "CAN ID") for i in o], shap[o])
    ax.set_xlabel("Mean |SHAP value| (XGBoost)")
    fig.savefig(OUT / "fig7_shap.png")
    plt.close(fig)
    # Figure 9 mirrors Table 1: 1 = yes, 0.5 = limited / partial / qualitative, 0 = no
    heat(np.array([[1, 0, 0, 1], [.5, 0, 0, 1], [.5, 0, .5, 1], [1, .5, .5, 1], [0, 0, .5, 1],
                   [1, 1, 1, 0]]),
         ["HCRL Car-Hacking", "HCRL Survival", "ROAD", "CAN-MIRGU", "CANdid", "SCAN-IDS"],
         ["Multi-class", "Severity", "ECU", "Real vehicle"], "fig9_coverage.png", (3.6, 3.4), "{:.1f}")
    save("auc", aucs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["checks", "dt", "rf", "xgb", "lgbm", "cat", "svm", "cnn", "cv",
                             "ttest", "ablation", "simple", "figures"])
    ap.add_argument("--model", default="rf", help="model for --stage cv")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    d = load()
    if a.stage in ("dt", "rf", "xgb", "lgbm", "cat"):
        fit_model(a.stage, d)
    elif a.stage == "cv":
        cv(d, a.model)
    else:
        globals()[a.stage](d)
