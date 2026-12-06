"""
Water Quality Prediction and Analysis (VOIS AICTE Batch 2, 2026-27)

What this script does:
    Combines the complete end-to-end machine learning workflow from
    notebooks/WaterQuality_Prediction.ipynb into a standalone Python script:
    1. Loads and inspects water_potability.csv.
    2. Performs data quality checks (missing values chart, duplicate check, target balance).
    3. Generates labeled EDA charts (class balance, distributions + KDE, boxplots, correlation heatmap).
    4. Performs a stratified 80/20 train/test split before any imputation to prevent data leakage.
    5. Builds leakage-free scikit-learn Pipelines (median imputation -> scaling -> balanced classifier).
    6. Runs 5-fold stratified CV and tunes Decision Tree & Random Forest models on F1 score.
    7. Evaluates all models on the held-out test set, saves confusion matrices and model_comparison.csv.
    8. Generates feature importance plots for Decision Tree and Random Forest.
    9. Tests predictions on both a complete water reading and a reading containing NaN values.
   10. Saves all trained pipelines (.pkl) and verifies reloading models/best_model.pkl.

How to run:
    From WaterQualityPrediction/ : python scripts/water_quality_prediction.py
    From any other folder      : python WaterQualityPrediction/scripts/water_quality_prediction.py

Important Note:
    Model predictions are strictly a preliminary screening aid and are NOT proof of safe
    drinking water. Official certified laboratory testing is required before consumption.
"""

import matplotlib
matplotlib.use("Agg")  # Save charts headlessly without opening GUI windows

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

try:
    from IPython.display import display
except ImportError:
    def display(obj):
        print(obj)

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_pipeline(estimator):
    """Wrap an estimator with median imputation and standard scaling to prevent data leakage."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


def main():
    # ====================================================
    # 2. IMPORTS AND SETUP
    # ====================================================
    print("[Step 2/11] Configuring paths and random seed...")
    RANDOM_STATE = 42
    np.random.seed(RANDOM_STATE)

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })

    # Resolve paths relative to WaterQualityPrediction/ regardless of current working directory
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE_DIR, "data", "water_potability.csv")
    OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print(f"Base Directory : {BASE_DIR}")
    print(f"Dataset Path   : {DATA_PATH} (exists={os.path.exists(DATA_PATH)})")
    print(f"RANDOM_STATE   : {RANDOM_STATE}")

    # ====================================================
    # 3. DATA LOADING AND INSPECTION
    # ====================================================
    print("\n[Step 3/11] Loading and inspecting dataset...")
    df_raw = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
    display(df_raw.head())

    print("\n=== Dataset Info ===")
    df_raw.info()

    print("\n=== Summary Statistics ===")
    display(df_raw.describe().T.round(3))

    # ====================================================
    # 4. DATA QUALITY CHECKS AND CLEANING
    # ====================================================
    print("\n[Step 4/11] Running data quality checks...")
    missing_df = pd.DataFrame({
        "Missing Count": df_raw.isna().sum(),
        "Missing %": (df_raw.isna().mean() * 100).round(2),
    }).sort_values("Missing Count", ascending=False)

    print("=== Missing Values Summary ===")
    display(missing_df)

    rows_with_na = df_raw.isna().any(axis=1).sum()
    print(f"Rows with >= 1 missing value: {rows_with_na:,} / {len(df_raw):,} ({rows_with_na / len(df_raw) * 100:.2f}%)")

    # Save missing values bar chart
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols_plot = missing_df.index[::-1]
    vals_plot = missing_df["Missing %"][::-1]
    colors = ["#d9534f" if v > 0 else "#5cb85c" for v in vals_plot]
    bars = ax.barh(cols_plot, vals_plot, color=colors, edgecolor="black", linewidth=0.5)
    for bar, col_name in zip(bars, cols_plot):
        cnt = int(missing_df.loc[col_name, "Missing Count"])
        pct = missing_df.loc[col_name, "Missing %"]
        ax.text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt} ({pct:.2f}%)",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, max(vals_plot) + 6)
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("Missing Values per Column in water_potability.csv", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "missing_values.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Check and remove exact duplicate rows (imputation is deferred to Pipeline after split)
    dup_count = int(df_raw.duplicated().sum())
    print(f"Exact duplicate rows found: {dup_count}")
    df = df_raw.drop_duplicates().reset_index(drop=True)
    print(f"Shape after duplicate removal: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Measure target class balance
    target_counts = df["Potability"].value_counts().sort_index()
    target_pct = (df["Potability"].value_counts(normalize=True).sort_index() * 100).round(2)
    class_summary = pd.DataFrame({
        "Label": ["0 (Non-Potable)", "1 (Potable)"],
        "Count": target_counts.values,
        "Percentage (%)": target_pct.values,
    })
    print("\n=== Target Class Balance ===")
    display(class_summary)

    # ====================================================
    # 5. EXPLORATORY DATA ANALYSIS (EDA)
    # ====================================================
    print("\n[Step 5/11] Generating EDA charts...")
    feature_cols = [c for c in df.columns if c != "Potability"]

    # 5.1 Class balance countplot
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df["Potability"].value_counts().sort_index()
    labels = ["Non-Potable (0)", "Potable (1)"]
    bars = ax.bar(labels, counts.values, color=["#4c72b0", "#55a868"], width=0.55, edgecolor="black", linewidth=0.7)
    total = len(df)
    for bar, cnt in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 30,
            f"{cnt:,}\n({cnt / total * 100:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )
    ax.set_ylim(0, max(counts.values) * 1.18)
    ax.set_ylabel("Number of Water Samples")
    ax.set_title("Target Class Distribution (Potability)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "class_balance.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5.2 Feature histograms with KDE overlays
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for idx, col in enumerate(feature_cols):
        ax = axes.ravel()[idx]
        s0 = df.loc[df["Potability"] == 0, col].dropna()
        s1 = df.loc[df["Potability"] == 1, col].dropna()
        s_all = df[col].dropna()
        bins = np.linspace(s_all.min(), s_all.max(), 26)
        ax.hist(s0, bins=bins, density=True, alpha=0.35, color="#4c72b0", label="Non-Potable (0)")
        ax.hist(s1, bins=bins, density=True, alpha=0.35, color="#55a868", label="Potable (1)")
        xs = np.linspace(s_all.min(), s_all.max(), 200)
        ax.plot(xs, stats.gaussian_kde(s0)(xs), color="#2c4d75", linewidth=1.8, label="KDE (0)")
        ax.plot(xs, stats.gaussian_kde(s1)(xs), color="#2d6a3e", linewidth=1.8, linestyle="--", label="KDE (1)")
        ax.set_title(f"{col} (skew={s_all.skew():.2f})", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        if idx == 0:
            ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Feature Distributions and KDE Overlays by Potability", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "distributions.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5.3 Boxplots by Potability
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for idx, col in enumerate(feature_cols):
        ax = axes.ravel()[idx]
        g0 = df.loc[df["Potability"] == 0, col].dropna()
        g1 = df.loc[df["Potability"] == 1, col].dropna()
        bp = ax.boxplot(
            [g0, g1],
            tick_labels=["Non-Potable (0)", "Potable (1)"],
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 1.6},
            flierprops={"marker": "o", "markersize": 3, "alpha": 0.45},
        )
        bp["boxes"][0].set_facecolor("#4c72b0")
        bp["boxes"][0].set_alpha(0.65)
        bp["boxes"][1].set_facecolor("#55a868")
        bp["boxes"][1].set_alpha(0.65)
        ax.set_title(col, fontweight="bold")
        ax.set_ylabel(col)
    fig.suptitle("Feature Boxplots by Potability Class", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "boxplots.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5.4 Correlation heatmap
    corr_matrix = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-0.3, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation (r)")
    cols = corr_matrix.columns.tolist()
    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right")
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr_matrix.iloc[i, j]
            txt_color = "white" if abs(val) > 0.45 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5)
    ax.set_title("Pearson Correlation Heatmap (All Features + Potability)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Correlations with Potability:")
    display(corr_matrix["Potability"].drop("Potability").sort_values(ascending=False).round(4))

    # ====================================================
    # 6. TRAIN / TEST SPLIT (STRATIFIED 80/20)
    # ====================================================
    print("\n[Step 6/11] Splitting into stratified 80/20 train and test sets...")
    X = df[feature_cols].copy()
    y = df["Potability"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    split_stats = pd.DataFrame({
        "Split": ["Train (80%)", "Test (20%)"],
        "Total Samples": [len(y_train), len(y_test)],
        "Class 0 Count": [(y_train == 0).sum(), (y_test == 0).sum()],
        "Class 1 Count": [(y_train == 1).sum(), (y_test == 1).sum()],
        "Class 0 (%)": [round((y_train == 0).mean() * 100, 2), round((y_test == 0).mean() * 100, 2)],
        "Class 1 (%)": [round((y_train == 1).mean() * 100, 2), round((y_test == 1).mean() * 100, 2)],
    })
    display(split_stats)

    # ====================================================
    # 7. PIPELINES, CROSS-VALIDATION & TUNING
    # ====================================================
    print("\n[Step 7/11] Running 5-fold CV and hyperparameter tuning...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    lr_pipe = build_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
    )
    dt_base_pipe = build_pipeline(
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    )
    rf_base_pipe = build_pipeline(
        RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1)
    )

    baseline_models = {
        "Logistic Regression": lr_pipe,
        "Decision Tree (Baseline)": dt_base_pipe,
        "Random Forest (Baseline)": rf_base_pipe,
    }

    cv_rows = []
    for name, pipe in baseline_models.items():
        f1_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        cv_rows.append({
            "Model": name,
            "CV F1 Mean": round(f1_scores.mean(), 4),
            "CV F1 Std": round(f1_scores.std(), 4),
        })

    print("=== 5-Fold Stratified CV F1 (Baselines) ===")
    display(pd.DataFrame(cv_rows))

    # Tune Decision Tree via GridSearchCV (scoring="f1")
    dt_grid = GridSearchCV(
        estimator=build_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
        param_grid={
            "model__max_depth": [4, 6, 8, 12, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 5, 10, 15],
        },
        cv=cv,
        scoring="f1",
        n_jobs=1,
        refit=True,
    )
    dt_grid.fit(X_train, y_train)

    # Tune Random Forest via RandomizedSearchCV (scoring="f1")
    rf_search = RandomizedSearchCV(
        estimator=build_pipeline(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1)),
        param_distributions={
            "model__n_estimators": [150, 250],
            "model__max_depth": [4, 6, 8, 12, None],
            "model__min_samples_leaf": [5, 10, 15, 20],
            "model__max_features": ["sqrt", 0.5],
        },
        n_iter=12,
        cv=cv,
        scoring="f1",
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)

    # Fit Logistic Regression on full training split
    lr_pipe.fit(X_train, y_train)

    dt_best_pipe = dt_grid.best_estimator_
    rf_best_pipe = rf_search.best_estimator_

    print(f"Decision Tree Best Params : {dt_grid.best_params_}")
    print(f"Decision Tree Best CV F1  : {dt_grid.best_score_:.4f}")
    print(f"Random Forest Best Params : {rf_search.best_params_}")
    print(f"Random Forest Best CV F1  : {rf_search.best_score_:.4f}")

    # ====================================================
    # 8. EVALUATION ON HELD-OUT TEST SET
    # ====================================================
    print("\n[Step 8/11] Evaluating final models on held-out test set...")
    final_models = {
        "Logistic Regression": lr_pipe,
        "Decision Tree (Tuned)": dt_best_pipe,
        "Random Forest (Tuned)": rf_best_pipe,
    }

    eval_rows = []
    cms = {}
    for name, pipe in final_models.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cms[name] = confusion_matrix(y_test, y_pred)
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1).mean()
        eval_rows.append({
            "Model": name,
            "CV_F1": round(cv_f1, 4),
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        })
        print(f"\n=== Classification Report: {name} ===")
        print(classification_report(y_test, y_pred, target_names=["Non-Potable (0)", "Potable (1)"]))

    comparison_df = pd.DataFrame(eval_rows).sort_values("F1", ascending=False).reset_index(drop=True)
    comparison_df.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)
    print("=== Model Comparison Table (Sorted by Test F1) ===")
    display(comparison_df)

    # Confusion matrix heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    class_names = ["Non-Potable (0)", "Potable (1)"]
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, rotation=15)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(name, fontweight="bold")
        row_sums = cm.sum(axis=1, keepdims=True)
        for i in range(2):
            for j in range(2):
                pct = cm[i, j] / row_sums[i, 0] * 100
                txt_color = "white" if cm[i, j] > cm.max() * 0.55 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=10)
    fig.suptitle("Test Set Confusion Matrices", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    best_row = comparison_df.iloc[0]
    best_model_name = best_row["Model"]
    best_model = final_models[best_model_name]
    print(
        f"Selected Best Model (by Test F1): {best_model_name} | "
        f"F1={best_row['F1']:.4f}, Precision={best_row['Precision']:.4f}, "
        f"Recall={best_row['Recall']:.4f}, Accuracy={best_row['Accuracy']:.4f}, "
        f"ROC-AUC={best_row['ROC_AUC']:.4f}"
    )

    # ====================================================
    # 9. FEATURE IMPORTANCE ANALYSIS
    # ====================================================
    print("\n[Step 9/11] Generating feature importance charts...")
    dt_imp = pd.Series(dt_best_pipe.named_steps["model"].feature_importances_, index=feature_cols).sort_values(ascending=True)
    rf_imp = pd.Series(rf_best_pipe.named_steps["model"].feature_importances_, index=feature_cols).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, imp, title, color in [
        (axes[0], dt_imp, "Decision Tree (Tuned) — Feature Importance", "#dd8452"),
        (axes[1], rf_imp, "Random Forest (Tuned) — Feature Importance", "#55a868"),
    ]:
        bars = ax.barh(imp.index, imp.values, color=color, edgecolor="black", linewidth=0.5)
        for bar in bars:
            ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.3f}", va="center", fontsize=9)
        ax.set_xlim(0, imp.max() * 1.18)
        ax.set_xlabel("Gini Importance")
        ax.set_title(title, fontweight="bold")
    fig.suptitle("Feature Importance Comparison (Tree-Based Models)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Top 3 Decision Tree features:", list(dt_imp.sort_values(ascending=False).head(3).index))
    print("Top 3 Random Forest features:", list(rf_imp.sort_values(ascending=False).head(3).index))

    # ====================================================
    # 10. SAMPLE PREDICTION TEST
    # ====================================================
    print("\n[Step 10/11] Running sample prediction tests (complete & with NaNs)...")
    sample_complete = pd.DataFrame([{
        "ph": 7.15,
        "Hardness": 195.0,
        "Solids": 20500.0,
        "Chloramines": 7.25,
        "Sulfate": 332.0,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 66.0,
        "Turbidity": 3.90,
    }])

    sample_with_nan = pd.DataFrame([{
        "ph": np.nan,
        "Hardness": 230.0,
        "Solids": 31000.0,
        "Chloramines": 9.10,
        "Sulfate": np.nan,
        "Conductivity": 510.0,
        "Organic_carbon": 17.5,
        "Trihalomethanes": 82.0,
        "Turbidity": 4.80,
    }])

    for label, row_df in [("Complete Reading", sample_complete), ("Reading with NaNs", sample_with_nan)]:
        pred_cls = int(best_model.predict(row_df)[0])
        pred_probs = best_model.predict_proba(row_df)[0]
        status = "Potable (1)" if pred_cls == 1 else "Non-Potable (0)"
        print(
            f"[{label}] Predicted Class: {status} | "
            f"P(Non-Potable=0) = {pred_probs[0]:.4f}, P(Potable=1) = {pred_probs[1]:.4f}"
        )

    # ====================================================
    # 11. SAVE MODELS AND RELOAD VERIFICATION
    # ====================================================
    print("\n[Step 11/11] Saving trained models and verifying reload...")
    model_artifacts = {
        "logistic_regression.pkl": lr_pipe,
        "decision_tree.pkl": dt_best_pipe,
        "random_forest.pkl": rf_best_pipe,
        "best_model.pkl": best_model,
    }

    for fname, obj in model_artifacts.items():
        out_file = os.path.join(MODELS_DIR, fname)
        joblib.dump(obj, out_file)
        print(f"Saved: {out_file} ({os.path.getsize(out_file):,} bytes)")

    reloaded_best = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    for label, row_df in [("Complete Reading", sample_complete), ("Reading with NaNs", sample_with_nan)]:
        orig_pred = int(best_model.predict(row_df)[0])
        orig_prob = best_model.predict_proba(row_df)[0]
        reld_pred = int(reloaded_best.predict(row_df)[0])
        reld_prob = reloaded_best.predict_proba(row_df)[0]
        assert orig_pred == reld_pred, "Prediction mismatch after reload!"
        assert np.allclose(orig_prob, reld_prob), "Probability mismatch after reload!"
        print(f"[Verified Reload Match - {label}] class={reld_pred}, probs={np.round(reld_prob, 4)}")

    print("\nProject completed successfully.")


if __name__ == "__main__":
    main()
