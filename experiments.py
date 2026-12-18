"""Extra experiments for the Parkinson drawing project.  Run:  python experiments.py

Uses only subject-wise evaluation (all drawings of one person stay in the same fold), because the
provided training/testing folders share people.  Experiments:
  A. Feature ablation (HOG only / stroke stats only / both) on spiral, wave and spiral+wave combined,
     repeated with several random seeds  -> mean +- std.
  B. Hyperparameter tuning with nested subject-wise cross-validation.
  C. ROC curves, per-class precision/recall and a misclassified-drawings figure.
Results are saved in the 'outputs' folder.   Use  python experiments.py --quick  for a fast test run.
"""
import re
import sys
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, cross_val_predict,
                                     cross_validate)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import CLASSES, SIZES, ensure_data, features, preprocess

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)
ensure_data(ROOT)

QUICK = "--quick" in sys.argv
SEED = 42
SEEDS = [42] if QUICK else [42, 1, 7]            # repeated runs for mean +- std
N_STATS = 6                                      # last 6 numbers of features() are stroke statistics


# ----------------------------------------------------------------------------- data
def load_kind(kind):
    """Features for every image of one drawing type (training + testing folders together)."""
    rows = {}
    for split in ("training", "testing"):
        for lab, cls in enumerate(CLASSES):
            for p in sorted((DATA / kind / split / cls).glob("*.png")):
                num = int(re.search(r"(\d+)$", p.stem[3:]).group(1))   # V03HE1 and V03HO01 -> 1
                rows[(p.stem[:3], cls, num)] = (features(preprocess(p, SIZES[kind])), lab, p)
    return rows


def build_datasets():
    """Returns {name: dict(X_hog, X_stats, y, g, paths)} for spiral, wave and spiral+wave combined."""
    sp, wv = load_kind("spiral"), load_kind("wave")
    out = {}
    for name, rows in (("spiral", sp), ("wave", wv)):
        keys = sorted(rows)
        F = np.array([rows[k][0] for k in keys])
        out[name] = dict(hog=F[:, :-N_STATS], stats=F[:, -N_STATS:],
                         y=np.array([rows[k][1] for k in keys]),
                         g=np.array([k[0] for k in keys]),
                         paths=[rows[k][2] for k in keys])
    keys = sorted(set(sp) & set(wv))          # same person, same class, same drawing number
    Fs, Fw = np.array([sp[k][0] for k in keys]), np.array([wv[k][0] for k in keys])
    out["combined"] = dict(hog=np.hstack([Fs[:, :-N_STATS], Fw[:, :-N_STATS]]),
                           stats=np.hstack([Fs[:, -N_STATS:], Fw[:, -N_STATS:]]),
                           y=np.array([sp[k][1] for k in keys]),
                           g=np.array([k[0] for k in keys]),
                           paths=[sp[k][2] for k in keys])
    return out


def feature_set(d, which):
    return {"HOG only": d["hog"], "Stats only": d["stats"], "HOG + stats": np.hstack([d["hog"], d["stats"]])}[which]


# ----------------------------------------------------------------------------- models
def models(seed=SEED):
    return {
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, random_state=seed)),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(max_features="sqrt", random_state=seed),
    }


GRIDS = {
    "SVM (RBF)": {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.001]},
    "Logistic Regression": {"logisticregression__C": [0.01, 0.1, 1, 10]},
    "Random Forest": {"n_estimators": [200, 400], "max_depth": [None, 10], "min_samples_leaf": [1, 2]},
    "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
}


def score_of(m, X):
    """Continuous score of class 'parkinson' (for ROC / AUC)."""
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)


def fmt(mean, std):
    return f"{mean:.3f} ± {std:.3f}"


# ----------------------------------------------------------------------------- A. ablation
def experiment_ablation(data, only=None):
    print("\n=== A. Feature ablation (subject-wise, repeated over seeds) ===")
    rows = []
    for dname, d in data.items():
        if only and dname not in only:
            continue
        for fs in ("HOG only", "Stats only", "HOG + stats"):
            X = feature_set(d, fs)
            for mname in models():
                res = {"accuracy": [], "f1": [], "roc_auc": []}
                for s in SEEDS:
                    cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)
                    r = cross_validate(models(s)[mname], X, d["y"], groups=d["g"], cv=cv,
                                       scoring=["accuracy", "f1", "roc_auc"])
                    for k in res:
                        res[k].append(r[f"test_{k}"].mean())
                row = dict(dataset=dname, features=fs, model=mname)
                for k, v in res.items():
                    row[k + "_mean"], row[k + "_std"] = np.mean(v), np.std(v)
                rows.append(row)
                print(f"{dname:9s} {fs:12s} {mname:20s} acc {fmt(row['accuracy_mean'], row['accuracy_std'])}"
                      f"  auc {fmt(row['roc_auc_mean'], row['roc_auc_std'])}")
    df = pd.DataFrame(rows).round(3)
    if only:                      # partial run: just return the rows (merged by the caller)
        return df
    save_ablation(df)
    return df


def save_ablation(df):
    df.to_csv(OUT / "ablation_results.csv", index=False)
    # figure: best model accuracy per feature set and dataset
    best = df.loc[df.groupby(["dataset", "features"])["accuracy_mean"].idxmax()]
    piv = best.pivot(index="dataset", columns="features", values="accuracy_mean")[["HOG only", "Stats only", "HOG + stats"]]
    piv.plot.bar(figsize=(8, 5), rot=0)
    plt.ylim(0, 1); plt.ylabel("Subject-wise accuracy (best model)")
    plt.title("Feature ablation: which features carry the signal?")
    plt.tight_layout(); plt.savefig(OUT / "ablation.png", dpi=100); plt.close()


# ----------------------------------------------------------------------------- B. tuning
def experiment_tuning(data):
    print("\n=== B. Hyperparameter tuning (nested subject-wise CV) ===")
    rows = []
    for dname, d in data.items():
        X, y, g = feature_set(d, "HOG + stats"), d["y"], d["g"]
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        for mname, base in models().items():
            acc, f1, auc, params = [], [], [], []
            for tr, te in outer.split(X, y, g):
                gs = GridSearchCV(base, GRIDS[mname], scoring="accuracy",
                                  cv=StratifiedGroupKFold(3, shuffle=True, random_state=SEED))
                gs.fit(X[tr], y[tr], groups=g[tr])
                pred, sc = gs.predict(X[te]), score_of(gs.best_estimator_, X[te])
                acc.append(accuracy_score(y[te], pred)); f1.append(f1_score(y[te], pred))
                auc.append(roc_auc_score(y[te], sc)); params.append(str(gs.best_params_))
            default = cross_validate(base, X, y, groups=g, cv=outer, scoring="accuracy")["test_score"]
            row = dict(dataset=dname, model=mname, default_acc=default.mean(), tuned_acc=np.mean(acc),
                       tuned_f1=np.mean(f1), tuned_auc=np.mean(auc),
                       most_common_best_params=pd.Series(params).mode()[0])
            rows.append(row)
            print(f"{dname:9s} {mname:20s} default {row['default_acc']:.3f} -> tuned {row['tuned_acc']:.3f}  {row['most_common_best_params']}")
    df = pd.DataFrame(rows).round(3)
    df.to_csv(OUT / "tuning_results.csv", index=False)
    return df


# ----------------------------------------------------------------------------- C. ROC + errors
def experiment_roc_and_errors(data):
    print("\n=== C. ROC curves, per-class metrics, misclassified drawings ===")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    rows, oof_best = [], {}
    for i, (dname, d) in enumerate(data.items()):
        X, y, g = feature_set(d, "HOG + stats"), d["y"], d["g"]
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        best_auc = -1
        for mname, m in models().items():
            meth = "predict_proba" if hasattr(m, "predict_proba") else "decision_function"
            sc = cross_val_predict(m, X, y, groups=g, cv=cv, method=meth)
            sc = sc[:, 1] if sc.ndim == 2 else sc
            pred = (sc >= (0.5 if meth == "predict_proba" else 0)).astype(int)
            auc = roc_auc_score(y, sc)
            fpr, tpr, _ = roc_curve(y, sc)
            ax[i].plot(fpr, tpr, label=f"{mname} (AUC {auc:.2f})")
            rows.append(dict(dataset=dname, model=mname, accuracy=accuracy_score(y, pred),
                             precision_parkinson=precision_score(y, pred), recall_parkinson=recall_score(y, pred),
                             recall_healthy=recall_score(y, pred, pos_label=0), f1=f1_score(y, pred), auc=auc))
            if auc > best_auc:
                best_auc, oof_best[dname] = auc, (mname, sc, pred)
        ax[i].plot([0, 1], [0, 1], "k--", lw=1)
        ax[i].set_title(f"ROC - {dname} (subject-wise)"); ax[i].set_xlabel("False positive rate")
        ax[i].set_ylabel("True positive rate"); ax[i].legend(loc="lower right", fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "roc_curves.png", dpi=100); plt.close()
    df = pd.DataFrame(rows).round(3)
    df.to_csv(OUT / "per_class_metrics.csv", index=False)
    print(df.to_string(index=False))

    # misclassified drawings (spiral and wave)
    for kind in ("spiral", "wave"):
        mname, sc, pred = oof_best[kind]
        d = data[kind]
        wrong = np.where(pred != d["y"])[0]
        wrong = wrong[np.argsort(-np.abs(sc[wrong] - np.median(sc)))][:8]   # show the clearest mistakes first
        if len(wrong) == 0:
            continue
        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        for a in axes.ravel():
            a.axis("off")
        for a, k in zip(axes.ravel(), wrong):
            a.imshow(cv2.imread(str(d["paths"][k]), 0), cmap="gray")
            a.set_title(f"{d['paths'][k].name}\ntrue: {CLASSES[d['y'][k]]}  pred: {CLASSES[pred[k]]}", fontsize=9)
        plt.suptitle(f"Misclassified {kind} drawings ({mname}, subject-wise)")
        plt.tight_layout(); plt.savefig(OUT / f"errors_{kind}.png", dpi=100); plt.close()
    return df


def main():
    data = build_datasets()
    for n, d in data.items():
        print(f"{n:9s} images={len(d['y'])}  people={len(set(d['g']))}  parkinson={d['y'].sum()}  healthy={(d['y'] == 0).sum()}")
    experiment_ablation(data)
    experiment_tuning(data)
    experiment_roc_and_errors(data)
    print("\nDONE. Results saved in the 'outputs' folder.")


if __name__ == "__main__":
    main()
