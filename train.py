"""
Customer Churn Prediction - end-to-end training script.

Usage:
    python train.py --data "data/E Commerce Dataset.xlsx"
    python train.py --data "data/E Commerce Dataset.xlsx" --shap
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ecom_utils import add_features, clean_data, get_schema, load_data, risk_segment

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("outputs")
MODELS = Path("models")
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# Business assumption used for threshold tuning:
# losing a customer costs 5x more than a wasted coupon / retention offer.
COST_FN, COST_FP = 5, 1


# --------------------------------------------------------------------------- EDA
def run_eda(df: pd.DataFrame, schema: dict) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))

    df["Churn"].map({0: "Stayed", 1: "Churned"}).value_counts().plot.bar(
        ax=axes[0, 0], color=["#4C72B0", "#C44E52"], rot=0)
    axes[0, 0].set_title("Churn distribution")

    # churn rate by up to three categorical / binary columns that exist in the file
    groupers = [c for c in ["Complain", "PreferedOrderCat", "PreferredPaymentMode",
                            "PreferredLoginDevice", "Gender"] if c in df.columns][:3]
    slots = [axes[0, 1], axes[0, 2], axes[1, 0]]
    for ax, col in zip(slots, groupers):
        (df.groupby(col)["Churn"].mean() * 100).sort_values().plot.barh(ax=ax, color="#C44E52")
        ax.set_title(f"Churn rate (%) by {col}")
    for ax in slots[len(groupers):]:
        ax.axis("off")

    if "Tenure" in df.columns:
        sns.histplot(data=df, x="Tenure", hue="Churn", bins=30, multiple="stack", ax=axes[1, 1])
        axes[1, 1].set_title("Tenure vs churn")
    else:
        axes[1, 1].axis("off")
    if "DaySinceLastOrder" in df.columns:
        sns.boxplot(data=df, x="Churn", y="DaySinceLastOrder", ax=axes[1, 2])
        axes[1, 2].set_title("Days since last order (0=stayed, 1=churned)")
    else:
        axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "eda_overview.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    sns.heatmap(df[schema["num_raw"] + ["Churn"]].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", annot_kws={"size": 7})
    plt.title("Correlation heatmap")
    plt.tight_layout()
    plt.savefig(OUT / "correlation_heatmap.png", dpi=150)
    plt.close()

    # missing-value report
    miss = df[schema["raw"]].isna().sum()
    miss[miss > 0].sort_values(ascending=False).to_csv(OUT / "missing_values.csv",
                                                       header=["missing_count"])


# ------------------------------------------------------------------ Pipeline
def build_pipeline(model, schema: dict) -> Pipeline:
    # 1) impute missing values -> 2) engineered features -> 3) scale/encode -> 4) model
    steps = [("num", SimpleImputer(strategy="median"), schema["num_raw"])]
    if schema["cat"]:
        steps.append(("cat", SimpleImputer(strategy="most_frequent"), schema["cat"]))
    impute = ColumnTransformer(steps, remainder="passthrough",
                               verbose_feature_names_out=False).set_output(transform="pandas")
    transformers = [("num", StandardScaler(), schema["num_raw"] + schema["eng"])]
    if schema["cat"]:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                             schema["cat"]))
    return Pipeline([
        ("impute", impute),
        ("features", FunctionTransformer(add_features, validate=False)),
        ("prep", ColumnTransformer(transformers)),
        ("model", model),
    ])


def candidate_models():
    """(name, estimator, parameter grid). No class_weight on purpose: probabilities stay close to
    real churn rates (a customer scored 30% churns ~30% of the time), and imbalance is handled by
    the tuned threshold instead."""
    return [
        ("Logistic Regression",
         LogisticRegression(max_iter=2000),
         {"model__C": [0.1, 1, 10]}),
        ("Random Forest",
         RandomForestClassifier(random_state=SEED, n_jobs=-1),
         {"model__n_estimators": [300, 500],
          "model__max_depth": [8, 12],
          "model__min_samples_leaf": [3, 5, 8]}),
        ("Gradient Boosting",
         HistGradientBoostingClassifier(random_state=SEED),
         {"model__learning_rate": [0.05, 0.1],
          "model__max_depth": [3, 5, None],
          "model__max_iter": [100, 200]}),
    ]


def metrics_at(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, proba),
    }


def best_threshold(y_true, proba) -> float:
    """Decision threshold with the lowest business cost (FN costs COST_FN, FP costs COST_FP)."""
    thresholds = np.arange(0.05, 0.91, 0.01)
    costs = []
    for t in thresholds:
        pred = proba >= t
        fn = np.sum((~pred) & (y_true == 1))
        fp = np.sum(pred & (y_true == 0))
        costs.append(COST_FN * fn + COST_FP * fp)
    return float(round(thresholds[int(np.argmin(costs))], 2))


def high_risk_threshold(y_true, proba, decision_thr, target_precision=0.70) -> float:
    """Lowest cut-off above the decision threshold where at least `target_precision`
    of the customers flagged are real churners -> the 'High' band."""
    for t in np.arange(max(decision_thr + 0.05, 0.40), 0.96, 0.01):
        flagged = proba >= t
        if flagged.sum() >= 20 and y_true[flagged].mean() >= target_precision:
            return float(round(t, 2))
    return float(round(max(0.5, decision_thr + 0.25), 2))


# ----------------------------------------------------------------------- Main
def main(data_path: str, use_shap: bool) -> None:
    raw = load_data(data_path)
    df = clean_data(raw)
    print(f"Loaded {len(df):,} customers | churn rate: {df['Churn'].mean():.1%}")
    schema = get_schema(df.columns)
    raw_features = schema["raw"]
    print(f"Using {len(raw_features)} input columns: {raw_features}")
    print(f"Engineered features: {schema['eng']}")
    print(f"Columns with missing values: {int((df[raw_features].isna().sum() > 0).sum())}")
    run_eda(df, schema)

    X, y = df[raw_features], df["Churn"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # ---- model selection with cross-validated grid search
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = [], {}
    for name, est, grid in candidate_models():
        print(f"Tuning {name} ...")
        gs = GridSearchCV(build_pipeline(est, schema), grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        fitted[name] = gs.best_estimator_
        proba = gs.best_estimator_.predict_proba(X_test)[:, 1]
        results.append({"Model": name, "CV ROC-AUC": gs.best_score_, **metrics_at(y_test, proba)})
        print(f"  best params: {gs.best_params_}")

    comparison = pd.DataFrame(results).set_index("Model").round(3)
    comparison.to_csv(OUT / "model_comparison.csv")
    print("\nModel comparison (test set, threshold 0.5):\n", comparison, "\n")

    best_name = comparison["CV ROC-AUC"].idxmax()
    best = fitted[best_name]
    print(f"Selected model: {best_name}")

    # ---- threshold tuning on out-of-fold predictions (no test-set leakage)
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thr = best_threshold(y_train.values, oof)
    thr_high = high_risk_threshold(y_train.values, oof, thr)
    print(f"Risk bands: Low < {thr:.2f} <= Medium < {thr_high:.2f} <= High")
    proba_test = best.predict_proba(X_test)[:, 1]
    final = metrics_at(y_test, proba_test, thr)
    print(f"Business-tuned threshold: {thr:.2f}")
    print("Final test metrics:", {k: round(v, 3) for k, v in final.items()})

    # ---- plots: ROC curves + confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, m in fitted.items():
        RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title("ROC curves (test set)")
    plt.tight_layout()
    plt.savefig(OUT / "roc_curves.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (proba_test >= thr).astype(int), display_labels=["Stay", "Churn"],
        cmap="Blues", ax=ax)
    ax.set_title(f"{best_name} @ threshold {thr:.2f}")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close()

    # ---- key churn drivers (permutation importance on raw features)
    pi = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values(ascending=False)
    imp.to_csv(OUT / "feature_importance.csv", header=["importance"])
    plt.figure(figsize=(8, 6))
    imp.head(12)[::-1].plot.barh(color="#4C72B0")
    plt.xlabel("Drop in ROC-AUC when feature is shuffled")
    plt.title("Top churn drivers")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close()
    print("\nTop 8 churn drivers:\n", imp.head(8).round(4))

    # ---- lift: how many churners are caught in the top 20% highest-risk customers
    order = np.argsort(-proba_test)
    top_n = max(1, int(0.2 * len(order)))
    caught = y_test.values[order][:top_n].sum() / max(1, y_test.sum())
    print(f"\nTop 20% highest-risk customers capture {caught:.0%} of all churners "
          f"(random targeting would capture 20%).")

    # ---- risk segmentation on the test set
    scored = X_test.copy()
    scored["ChurnProbability"] = proba_test.round(3)
    scored["RiskSegment"] = [risk_segment(p, thr, thr_high) for p in proba_test]
    scored["ActualChurn"] = y_test.values
    scored.to_csv(OUT / "scored_customers.csv", index=False)
    seg = (scored.groupby("RiskSegment")
           .agg(Customers=("ActualChurn", "size"), ActualChurnRate=("ActualChurn", "mean"))
           .reindex(["Low", "Medium", "High"]))
    seg["Customers"] = seg["Customers"].fillna(0).astype(int)
    seg = seg.round(3)
    seg.to_csv(OUT / "risk_segments.csv")
    print("\nRisk segments (validation):\n", seg)

    # ---- optional SHAP explanation
    if use_shap:
        try:
            import shap
            prep = Pipeline(best.steps[:-1])
            names = best.named_steps["prep"].get_feature_names_out()
            Xs = pd.DataFrame(prep.transform(X_test.sample(200, random_state=SEED)), columns=names)
            bg = pd.DataFrame(prep.transform(X_train.sample(100, random_state=SEED)), columns=names)
            explainer = shap.Explainer(lambda d: best.named_steps["model"].predict_proba(d)[:, 1], bg)
            shap.summary_plot(explainer(Xs), Xs, show=False, max_display=15)
            plt.tight_layout()
            plt.savefig(OUT / "shap_summary.png", dpi=150)
            plt.close()
            print("Saved SHAP summary plot.")
        except Exception as e:  # SHAP is optional
            print("SHAP skipped:", e)

    # ---- save everything the app needs
    num_stats = {c: [float(df[c].min()), float(df[c].max()), float(df[c].median())]
                 for c in schema["num_raw"]}
    cat_options = {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in schema["cat"]}
    joblib.dump({"pipeline": best, "threshold": thr, "high_threshold": thr_high,
                 "model_name": best_name,
                 "raw_features": raw_features, "num_stats": num_stats,
                 "cat_options": cat_options},
                MODELS / "churn_model.joblib")
    with open(OUT / "final_metrics.json", "w") as f:
        json.dump({"model": best_name, "threshold": thr, "high_threshold": thr_high,
                   "top20pct_churners_captured": round(float(caught), 3),
                   **{k: round(v, 4) for k, v in final.items()}}, f, indent=2)
    print("\nSaved model to models/churn_model.joblib. All plots/tables are in outputs/.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/E Commerce Dataset.xlsx")
    ap.add_argument("--shap", action="store_true", help="also create a SHAP summary plot")
    args = ap.parse_args()
    main(args.data, args.shap)
