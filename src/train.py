"""Train, tune and compare models for predicting injury vs no-injury AV crashes.

Models: Dummy baseline, Logistic Regression, KNN, Decision Tree, Neural Network (MLP)
on tabular crash features, plus a TF-IDF + Logistic Regression model on the crash
narratives (with outcome sentences removed). The best tabular model is saved to
models/injury_model.joblib together with its decision threshold.

Run:  python src/train.py data/SGO-2021-01_Incident_Reports_ADS.csv
"""
import inspect
import json
import os
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, accuracy_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

sys.path.insert(0, os.path.dirname(__file__))
from balanced_mlp import OversampledMLP  # noqa: E402  (own file so saved models can load it)
from data import (CATEGORICAL, NUMERIC, TARGET, flag_columns, load_dataset,  # noqa: E402
                  mask_injury_text)

SEED = 42

# scikit-learn 1.7+ lets MLPClassifier take sample weights; older versions (e.g. Anaconda's 1.6)
# don't, so there the injury crashes are oversampled inside each training fold instead.
MLP_TAKES_WEIGHTS = "sample_weight" in inspect.signature(MLPClassifier.fit).parameters


BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def make_preprocessor(flags):
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                              sparse_output=False), CATEGORICAL),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("flag", "passthrough", flags),
    ])


def model_grid(flags):
    pre = lambda: make_preprocessor(flags)  # noqa: E731
    drop_constant = lambda: VarianceThreshold(threshold=0.005)  # noqa: E731
    return {
        "Baseline (always 'no injury')": (
            Pipeline([("pre", pre()), ("clf", DummyClassifier(strategy="prior"))]), {}),
        "Logistic Regression": (
            Pipeline([("pre", pre()), ("vt", drop_constant()),
                      ("clf", LogisticRegression(max_iter=4000, class_weight="balanced"))]),
            {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]}),
        "KNN": (
            Pipeline([("pre", pre()), ("vt", drop_constant()),
                      ("kbest", SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=SEED))),
                      ("clf", KNeighborsClassifier())]),
            {"kbest__k": [10, 20, 40], "clf__n_neighbors": [15, 31, 51],
             "clf__weights": ["uniform", "distance"]}),
        "Decision Tree": (
            Pipeline([("pre", pre()), ("vt", drop_constant()),
                      ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=SEED))]),
            {"clf__max_depth": [3, 4, 6, 8], "clf__min_samples_leaf": [10, 25, 50]}),
        "Neural Network (MLP)": (
            Pipeline([("pre", pre()), ("vt", drop_constant()),
                      ("clf", (MLPClassifier if MLP_TAKES_WEIGHTS else OversampledMLP)(max_iter=500, random_state=SEED))]),
            {"clf__hidden_layer_sizes": [(16,), (32,), (32, 16)], "clf__alpha": [0.01, 0.1, 1.0]}),
    }


def best_threshold(y, proba):
    """Threshold that maximizes F1 on out-of-fold training predictions (never on test)."""
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    i = int(np.nanargmax(f1[:-1])) if len(t) else 0
    return float(t[i]) if len(t) else 0.5


def scores(y, proba, thr):
    pred = (proba >= thr).astype(int)
    return {
        "PR-AUC (avg precision)": average_precision_score(y, proba),
        "ROC-AUC": roc_auc_score(y, proba) if len(np.unique(proba)) > 1 else 0.5,
        "Recall (injury)": recall_score(y, pred, zero_division=0),
        "Precision (injury)": precision_score(y, pred, zero_division=0),
        "F1 (injury)": f1_score(y, pred, zero_division=0),
        "Accuracy": accuracy_score(y, pred),
    }


def main(csv_path):
    for d in ("models", "results", "figures"):
        os.makedirs(d, exist_ok=True)
    feats, clean = load_dataset(csv_path)
    flags = flag_columns(feats)
    X = feats[CATEGORICAL + NUMERIC + flags]
    y = feats[TARGET].values
    idx_train, idx_test = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_test, y_train, y_test = X.iloc[idx_train], X.iloc[idx_test], y[idx_train], y[idx_test]
    print(f"train={len(X_train)} test={len(X_test)} injury rate train={y_train.mean():.3f} test={y_test.mean():.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # repeated 5-fold x 3 gives a steadier estimate for choosing the final model (only 36 test injuries)
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rows, fitted, curves = [], {}, {}
    for name, (pipe, grid) in model_grid(flags).items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid or {"clf__strategy": ["prior"]}, scoring="average_precision",
                          cv=cv, n_jobs=-1, return_train_score=True)
        # MLP has no class_weight option, so injury crashes get bigger sample weights instead
        fit_params = ({"clf__sample_weight": compute_sample_weight("balanced", y_train)}
                      if "MLP" in name and MLP_TAKES_WEIGHTS else {})
        gs.fit(X_train, y_train, **fit_params)
        best = gs.best_estimator_
        oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba", params=fit_params)[:, 1]
        rep = cross_val_score(best, X_train, y_train, cv=rcv, scoring="average_precision", params=fit_params)
        thr = best_threshold(y_train, oof) if "Baseline" not in name else 0.5
        p_test = best.predict_proba(X_test)[:, 1]
        p_train = best.predict_proba(X_train)[:, 1]
        s = scores(y_test, p_test, thr)
        s.update({
            "Model": name, "Best params": {k.split("__")[-1]: v for k, v in gs.best_params_.items()},
            "Threshold": thr,
            "Train PR-AUC": average_precision_score(y_train, p_train),
            "CV PR-AUC": rep.mean(), "CV PR-AUC std": rep.std(),
            "Fit seconds": round(time.time() - t0, 1),
        })
        rows.append(s)
        fitted[name] = (best, thr)
        curves[name] = p_test
        print(f"{name:32s} test PR-AUC={s['PR-AUC (avg precision)']:.3f} ROC={s['ROC-AUC']:.3f} "
              f"recall={s['Recall (injury)']:.2f} prec={s['Precision (injury)']:.2f} "
              f"trainAP={s['Train PR-AUC']:.3f} cvAP={s['CV PR-AUC']:.3f} {gs.best_params_}")

    # ---- text model on narratives (outcome sentences removed) ----
    text = clean["Narrative"].map(mask_injury_text).values
    leak_left = sum(bool(pd.Series([t]).str.contains("injur|hospital", case=False).iloc[0]) for t in text)
    t_pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000,
                                                 stop_words="english", sublinear_tf=True)),
                       ("clf", LogisticRegression(max_iter=4000, class_weight="balanced"))])
    gs = GridSearchCV(t_pipe, {"clf__C": [0.3, 1, 3, 10]}, scoring="average_precision", cv=cv, n_jobs=-1,
                      return_train_score=True)
    gs.fit(text[idx_train], y_train)
    oof = cross_val_predict(gs.best_estimator_, text[idx_train], y_train, cv=cv, method="predict_proba")[:, 1]
    thr = best_threshold(y_train, oof)
    p_test = gs.best_estimator_.predict_proba(text[idx_test])[:, 1]
    rep = cross_val_score(gs.best_estimator_, text[idx_train], y_train, cv=rcv, scoring="average_precision")
    s = scores(y_test, p_test, thr)
    s.update({"Model": "Text: TF-IDF + Logistic Regression", "Best params": {"C": gs.best_params_["clf__C"]},
              "Threshold": thr,
              "Train PR-AUC": average_precision_score(y_train, gs.best_estimator_.predict_proba(text[idx_train])[:, 1]),
              "CV PR-AUC": rep.mean(), "CV PR-AUC std": rep.std(), "Fit seconds": None})
    rows.append(s)
    curves[s["Model"]] = p_test
    print(f"{'Text TF-IDF+LR':32s} test PR-AUC={s['PR-AUC (avg precision)']:.3f} recall={s['Recall (injury)']:.2f} "
          f"prec={s['Precision (injury)']:.2f} (narratives still mentioning injury after masking: {leak_left})")
    text_best = gs.best_estimator_

    # ---- combined model: tabular features + narrative text in one logistic regression ----
    Xc = X.assign(narrative=text)
    comb = Pipeline([
        ("pre", ColumnTransformer([
            ("tab", make_preprocessor(flags), CATEGORICAL + NUMERIC + flags),
            ("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000,
                                    stop_words="english", sublinear_tf=True), "narrative")])),
        ("clf", LogisticRegression(max_iter=4000, class_weight="balanced"))])
    gsc = GridSearchCV(comb, {"clf__C": [0.1, 0.3, 1, 3]}, scoring="average_precision", cv=cv, n_jobs=-1)
    gsc.fit(Xc.iloc[idx_train], y_train)
    oof = cross_val_predict(gsc.best_estimator_, Xc.iloc[idx_train], y_train, cv=cv, method="predict_proba")[:, 1]
    thr_c = best_threshold(y_train, oof)
    p_c = gsc.best_estimator_.predict_proba(Xc.iloc[idx_test])[:, 1]
    rep = cross_val_score(gsc.best_estimator_, Xc.iloc[idx_train], y_train, cv=rcv, scoring="average_precision")
    sc = scores(y_test, p_c, thr_c)
    sc.update({"Model": "Tabular + text (Logistic Regression)", "Best params": {"C": gsc.best_params_["clf__C"]},
               "Threshold": thr_c,
               "Train PR-AUC": average_precision_score(y_train, gsc.best_estimator_.predict_proba(Xc.iloc[idx_train])[:, 1]),
               "CV PR-AUC": rep.mean(), "CV PR-AUC std": rep.std(), "Fit seconds": None})
    rows.append(sc)
    curves[sc["Model"]] = p_c
    print(f"{'Tabular+text LR':32s} test PR-AUC={sc['PR-AUC (avg precision)']:.3f} cv={rep.mean():.3f}")

    vocab = np.array(text_best.named_steps["tfidf"].get_feature_names_out())
    coefs = text_best.named_steps["clf"].coef_[0]
    top_text_terms = vocab[np.argsort(coefs)[::-1][:15]].tolist()

    res = pd.DataFrame(rows).set_index("Model")
    res.to_csv("results/model_comparison.csv")

    # ---- pick best tabular model by CV PR-AUC (test set is only for the final report) ----
    tab = res.drop(index=[r for r in res.index if "ext" in r or r.startswith("Baseline")])
    # One-standard-error rule: take the simplest model whose CV score is within one standard
    # error of the top CV score. The MLP edges ahead on CV but nearly memorizes the training
    # set (train PR-AUC ~0.99), so a simpler model within noise is the safer choice.
    top = tab["CV PR-AUC"].idxmax()
    # standard error over the 5 folds (repeats of the same data are not independent)
    se = tab.loc[top, "CV PR-AUC std"] / np.sqrt(5)
    simplicity = ["Logistic Regression", "Decision Tree", "KNN", "Neural Network (MLP)"]
    best_name = next(m for m in simplicity if tab.loc[m, "CV PR-AUC"] >= tab.loc[top, "CV PR-AUC"] - se)
    print(f"Top CV model: {top}; one-SE cutoff {tab.loc[top, 'CV PR-AUC'] - se:.3f} -> chosen: {best_name}")
    best_model, best_thr = fitted[best_name]
    joblib.dump({"model": best_model, "threshold": best_thr, "model_name": best_name,
                 "categorical": CATEGORICAL, "numeric": NUMERIC, "flags": flags,
                 "trained_on": os.path.basename(csv_path)}, "models/injury_model.joblib")
    import sklearn
    with open("models/model_info.json", "w") as f:  # lets predict.py spot a version mismatch before loading
        json.dump({"sklearn_version": sklearn.__version__, "model_name": best_name}, f)
    print("Saved best model:", best_name, "threshold", round(best_thr, 3))

    # ---- detailed analysis of the best model ----
    p_best = curves[best_name]
    pred_best = (p_best >= best_thr).astype(int)
    cm = confusion_matrix(y_test, pred_best)
    test_df = feats.iloc[idx_test].assign(proba=p_best, pred=pred_best)

    def slice_perf(col, min_n=12):
        out = {}
        for k, g in test_df.groupby(col):
            if len(g) >= min_n and g[TARGET].sum() >= 2:
                out[str(k)] = {"n": int(len(g)), "injuries": int(g[TARGET].sum()),
                               "recall": round(recall_score(g[TARGET], g["pred"], zero_division=0), 2),
                               "precision": round(precision_score(g[TARGET], g["pred"], zero_division=0), 2)}
        return out

    analysis = {
        "best_model": best_name, "threshold": best_thr,
        "confusion_matrix": {"TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1])},
        "test_size": int(len(y_test)), "test_injuries": int(y_test.sum()),
        "by_crash_with": slice_perf("crash_with"), "by_company": slice_perf("company"),
        "by_sv_movement": slice_perf("sv_movement"), "by_state": slice_perf("state"),
        "top_text_terms_for_injury": top_text_terms,
    }

    # interpretability: logistic regression coefficients + decision tree rules
    lr = fitted["Logistic Regression"][0]
    names = lr.named_steps["pre"].get_feature_names_out()
    names = names[lr.named_steps["vt"].get_support()]
    coef = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values()
    analysis["lr_top_positive"] = {k: round(float(v), 3) for k, v in coef.tail(10)[::-1].items()}
    analysis["lr_top_negative"] = {k: round(float(v), 3) for k, v in coef.head(8).items()}
    dt = fitted["Decision Tree"][0]
    dt_names = dt.named_steps["pre"].get_feature_names_out()[dt.named_steps["vt"].get_support()]
    analysis["decision_tree_rules"] = export_text(dt.named_steps["clf"], feature_names=list(dt_names), max_depth=3)
    imp = pd.Series(dt.named_steps["clf"].feature_importances_, index=dt_names).sort_values(ascending=False)
    analysis["dt_top_importances"] = {k: round(float(v), 3) for k, v in imp.head(10).items()}

    with open("results/analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)
    with open("results/decision_tree_rules.txt", "w") as f:
        f.write(analysis["decision_tree_rules"])

    # ---- figures ----
    order = res.sort_values("PR-AUC (avg precision)").index
    fig, ax = plt.subplots(figsize=(8.5, 4))
    vals = res.loc[order, "PR-AUC (avg precision)"]
    colors = [ORANGE if m == best_name else BLUE for m in order]
    ax.barh(order, vals, color=colors, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=11, color=INK)
    ax.axvline(y_test.mean(), color=MUTED, ls="--", lw=1)
    ax.text(y_test.mean() + 0.005, -0.75, "chance level", color=MUTED, fontsize=9)
    ax.set_xlabel("PR-AUC on held-out test set (higher is better)")
    ax.set_title("Model comparison: how well each model ranks injury crashes", loc="left", fontsize=12, color=INK)
    ax.set_xlim(0, vals.max() * 1.25)
    ax.set_ylim(-0.9, len(order) - 0.5)
    ax.grid(axis="y", visible=False)
    fig.savefig("figures/model_comparison.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    palette = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#6a4ce2", "#008a17"]
    for c, name in zip(palette, [m for m in res.index if not m.startswith("Baseline")]):
        p, r, _ = precision_recall_curve(y_test, curves[name])
        ax.plot(r, p, color=c, lw=2, label=f"{name} ({res.loc[name, 'PR-AUC (avg precision)']:.2f})")
    ax.axhline(y_test.mean(), color=MUTED, ls="--", lw=1, label=f"Chance ({y_test.mean():.2f})")
    ax.set_xlabel("Recall: share of injury crashes caught")
    ax.set_ylabel("Precision: share of flags that are real injuries")
    ax.set_title("Precision-recall curves (test set)", loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig("figures/pr_curves.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=16,
                color="white" if v > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["Pred: no injury", "Pred: injury"])
    ax.set_yticks([0, 1], ["Actual: no injury", "Actual: injury"])
    ax.set_title(f"{best_name}: confusion matrix (test)", loc="left", fontsize=11, color=INK)
    fig.savefig("figures/confusion_matrix.png")
    plt.close(fig)

    top = pd.concat([coef.tail(8), coef.head(5)]).sort_values()
    pretty = (top.index.str.replace(r"^(cat|num|flag)__", "", regex=True)
              .str.replace("flag_", "").str.replace("_", " "))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(pretty, top.values, color=[ORANGE if v > 0 else BLUE for v in top.values], height=0.6)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("Logistic regression coefficient (right = raises injury odds)")
    ax.set_title("What pushes a crash toward 'injury'", loc="left", fontsize=12, color=INK)
    ax.grid(axis="y", visible=False)
    fig.savefig("figures/lr_coefficients.png")
    plt.close(fig)

    print(res[["PR-AUC (avg precision)", "ROC-AUC", "Recall (injury)", "Precision (injury)",
               "F1 (injury)", "Accuracy", "Train PR-AUC", "CV PR-AUC"]].round(3).to_string())
    print(json.dumps({k: v for k, v in analysis.items() if k != "decision_tree_rules"}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/SGO-2021-01_Incident_Reports_ADS.csv")
