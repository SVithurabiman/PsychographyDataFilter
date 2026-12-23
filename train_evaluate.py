#!/usr/bin/env python
"""
Train on the training users, test on the separate test users, select the top SHAP features,
and re-evaluate with only those features. Classifiers: Random Forest, XGBoost, LightGBM
(100 trees, seed 42).

Steps:
    1) all 12 features -> train on features/train_features.csv (70% of users),
                          score on features/test_features.csv (the other 30% of users)
    2) SHAP on the all-feature models (training rows only) -> top-k features per model
    3) top-k features  -> new model trained on only those features, scored on the same test users

Input : features/train_features.csv, test_features.csv   (from extract_features.py)
Output: results/eval/
    accuracy.csv            accuracy: one row per model, columns = all features / top SHAP features
    f1.csv                  macro F1 (mean of the per-class F1s), same layout as accuracy.csv
    scores.csv              all metrics: Accuracy, Precision, Recall, F1 (micro) + macro/weighted F1,
                            train/test time; one row per model x feature set (all / shap_top)
    per_class_f1.csv        F1 for ECG, EEG, Body sway, Non-biometric; same rows as scores.csv
    shap_importance.csv     mean |SHAP| of all 12 features for each all-feature model (used for selection)
    selected_features.csv   top SHAP features chosen for each model (column name + readable name)
    shap_top_by_class.csv   mean |SHAP| per model x top-k feature x class (top-k models)
    shap_top_features.png   one figure, one panel per model (top-k models), bars stacked by class, shared legend

Usage:
    python train_evaluate.py
    python train_evaluate.py --top-k 4 --shap-samples 2000
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # no display on the server; plots go to files
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 16})       # minimum font size of every plot
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from extract_features import FEATURE_COLS

BASE      = os.path.dirname(os.path.abspath(__file__))
FEAT_DIR  = os.path.join(BASE, "features")
EVAL_DIR  = os.path.join(BASE, "results", "eval")
SEED      = 42
CLASSES   = ["ECG", "EEG", "Body sway", "Non-biometric"]     # labels 0, 1, 2, 3

# readable feature names for plots and selected_features.csv
_ORD = {1: "1st", 2: "2nd", 3: "3rd"}
FEATURE_LABELS = {**{f"fuzzEn{m}": f"Fuzz Ent. ({_ORD.get(m, f'{m}th')} Dim)" for m in range(1, 11)},
                  "psd_mean": "Mean of PSD", "psd_std": "Std. Dev. of PSD"}

# column names of accuracy.csv / f1.csv
SETTINGS = {"all": "All features", "shap_top": "Top SHAP features"}


def make_models():
    return [
        ("Random Forest", RandomForestClassifier(random_state=SEED, n_estimators=100, n_jobs=1)),
        ("XGBoost",       XGBClassifier(random_state=SEED, n_estimators=100, n_jobs=1)),
        ("LightGBM",      LGBMClassifier(random_state=SEED, n_estimators=100, n_jobs=1, verbose=-1)),
    ]


def load_xy(path):
    """The 12 feature columns and the label (record/user/split/noisy columns are left out)."""
    df = pd.read_csv(path)
    return df[FEATURE_COLS], df["label"].astype(int)


def fit_and_score(name, model, feats, feature_set, X_train, y_train, X_test, y_test):
    """Train on X_train[feats] only, then score on X_test[feats]."""
    t = time.time(); model.fit(X_train[feats], y_train); train_time = time.time() - t
    t = time.time(); y_pred = model.predict(X_test[feats]); test_time = time.time() - t
    s = dict(model=name, feature_set=feature_set, features=" ".join(feats),
             Accuracy=accuracy_score(y_test, y_pred),
             Precision=precision_score(y_test, y_pred, average="micro"),
             Recall=recall_score(y_test, y_pred, average="micro"),
             F1=f1_score(y_test, y_pred, average="micro"),
             F1_macro=f1_score(y_test, y_pred, average="macro"),
             F1_weighted=f1_score(y_test, y_pred, average="weighted"),
             train_time_s=train_time, test_time_s=test_time)
    p = dict(model=name, feature_set=feature_set,
             **dict(zip(CLASSES, f1_score(y_test, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0))))
    print(f"{name:14s} {feature_set:9s} acc={s['Accuracy']:.4f}  "
          f"F1(micro)={s['F1']:.4f}  F1(macro)={s['F1_macro']:.4f}", flush=True)
    return model, s, p


def shap_importance(model, X):
    """Mean |SHAP| per feature, averaged over samples and classes."""
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)   # -> (samples, features, classes)
    if sv.ndim == 2:
        sv = sv[..., None]
    return pd.Series(np.abs(sv).mean(axis=(0, 2)), index=X.columns), sv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=os.path.join(FEAT_DIR, "train_features.csv"), help="training feature file")
    ap.add_argument("--test", default=os.path.join(FEAT_DIR, "test_features.csv"), help="test feature file")
    ap.add_argument("--out", default=EVAL_DIR, help="output folder")
    ap.add_argument("--top-k", type=int, default=3, help="number of SHAP features to keep (default 3)")
    ap.add_argument("--shap-samples", type=int, default=0,
                    help="training rows used for SHAP (random subset, for speed; 0 = all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    X_train, y_train = load_xy(a.train)
    X_test, y_test = load_xy(a.test)
    print(f"train {len(X_train)} rows {y_train.value_counts().sort_index().to_dict()}; "
          f"test {len(X_test)} rows {y_test.value_counts().sort_index().to_dict()}", flush=True)

    X_shap = X_train
    if a.shap_samples and len(X_train) > a.shap_samples:
        X_shap = X_train.sample(a.shap_samples, random_state=SEED)

    scores, per_class, importance, selected = [], [], {}, []
    all_feats = list(FEATURE_COLS)

    # 1) all 12 features
    fitted = []
    for name, model in make_models():
        model, s, p = fit_and_score(name, model, all_feats, "all", X_train, y_train, X_test, y_test)
        fitted.append((name, model)); scores.append(s); per_class.append(p)

    # 2) SHAP importance (on training rows) of each all-feature model -> top-k features
    top_feats = {}
    for name, model in fitted:
        imp, _ = shap_importance(model, X_shap)
        importance[name] = imp
        top = list(imp.sort_values(ascending=False).index[:a.top_k])
        top_feats[name] = top
        row = dict(model=name)
        for i, f in enumerate(top, 1):
            row[f"feature_{i}"] = f
            row[f"feature_{i}_name"] = FEATURE_LABELS.get(f, f)
        selected.append(row)
        print(f"{name:14s} top {a.top_k} SHAP features: {[FEATURE_LABELS.get(f, f) for f in top]}", flush=True)

    # 3) new model trained on only its own top-k features, and the SHAP values of this model
    shap_by_class = []
    for name, model in make_models():
        feats = top_feats[name]
        model, s, p = fit_and_score(name, model, feats, "shap_top", X_train, y_train, X_test, y_test)
        scores.append(s); per_class.append(p)

        _, sv = shap_importance(model, X_shap[feats])
        for c in range(sv.shape[-1]):                      # mean |SHAP| per feature and class
            for f, v in zip(feats, np.abs(sv[..., c]).mean(axis=0)):
                shap_by_class.append(dict(model=name, feature=f, name=FEATURE_LABELS.get(f, f),
                                          signal=CLASSES[c], mean_abs_shap=v))

    # SHAP of the top-k models: one figure, one panel per model, bars stacked by class, shared legend
    sbc = pd.DataFrame(shap_by_class)
    sbc.to_csv(os.path.join(a.out, "shap_top_by_class.csv"), index=False)
    colors = ["#d62728", "#9467bd", "#2ca02c", "#1f77b4"]          # ECG, EEG, Body sway, Non-biometric
    names = [n for n, _ in make_models()]
    fig, axes = plt.subplots(1, len(names), figsize=(5.5 * len(names), 4.2))
    for ax, name in zip(axes, names):
        t = sbc[sbc.model == name].pivot(index="name", columns="signal", values="mean_abs_shap")[CLASSES]
        t = t.loc[t.sum(axis=1).sort_values().index]                # most important feature on top
        left = np.zeros(len(t))
        for cls, col in zip(CLASSES, colors):
            ax.barh(t.index, t[cls], left=left, color=col, label=cls)
            left += t[cls].to_numpy()
        ax.set_title(name, fontsize=16)
        ax.set_xlabel("Mean |SHAP value|", fontsize=16)
        ax.tick_params(labelsize=16)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(CLASSES), fontsize=16, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(a.out, "shap_top_features.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    scores_df = pd.DataFrame(scores)
    scores_df.to_csv(os.path.join(a.out, "scores.csv"), index=False)
    # accuracy and macro F1 as separate tables: one row per model, one column per feature set
    for metric, fname in (("Accuracy", "accuracy.csv"), ("F1_macro", "f1.csv")):
        t = scores_df.pivot(index="model", columns="feature_set", values=metric)[list(SETTINGS)].round(4)
        t.columns = list(SETTINGS.values())
        t.reindex([n for n, _ in make_models()]).rename_axis("Model").to_csv(os.path.join(a.out, fname))
    pd.DataFrame(per_class).to_csv(os.path.join(a.out, "per_class_f1.csv"), index=False)
    imp_df = pd.DataFrame(importance).rename_axis("feature")
    imp_df.insert(0, "name", [FEATURE_LABELS.get(f, f) for f in imp_df.index])
    imp_df.to_csv(os.path.join(a.out, "shap_importance.csv"))
    pd.DataFrame(selected).to_csv(os.path.join(a.out, "selected_features.csv"), index=False)
    print(f"saved results to {a.out}", flush=True)


if __name__ == "__main__":
    main()
