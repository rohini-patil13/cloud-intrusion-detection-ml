"""
Machine Learning-Based Intrusion Detection for Cloud Networks:
Comparing Random Forest, XGBoost, and Neural Networks

MCA Minor Project - experiment script

What it does
------------
Trains and compares five classifiers (Logistic Regression, Decision Tree,
Random Forest, XGBoost, Neural Network/MLP) for binary intrusion detection
(normal = 0, attack = 1) on two public benchmark datasets:
    1. UNSW-NB15  (official training-set / testing-set CSV files)
    2. NSL-KDD    (KDDTrain+.txt / KDDTest+.txt)

For every dataset it saves, into the output folder:
    - results_<dataset>.csv            (Accuracy, Precision, Recall, F1, ROC-AUC, times)
    - metrics_<dataset>.png            (bar chart comparing the models)
    - confusion_matrix_<dataset>.png   (best model by F1)
    - roc_<dataset>.png                (ROC curves of all models)
    - feature_importance_<dataset>.png (Random Forest, top 15 features)

How to run (Google Colab / Kaggle / local)
------------------------------------------
    pip install pandas numpy scikit-learn matplotlib seaborn xgboost
    python cloud_ids_experiment.py \
        --unsw-train UNSW_NB15_training-set.csv \
        --unsw-test  UNSW_NB15_testing-set.csv \
        --nsl-train  KDDTrain+.txt \
        --nsl-test   KDDTest+.txt \
        --out results

You can pass only one dataset (for example just the two UNSW files).
"""

import argparse
import os
import time
import warnings

import matplotlib

matplotlib.use("Agg")  # works without a display (Colab, servers)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:  # fall back so the script still runs
    from sklearn.ensemble import HistGradientBoostingClassifier

    HAS_XGB = False

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# 1. Dataset loaders
# ----------------------------------------------------------------------------
NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]


def load_unsw(train_path, test_path):
    """UNSW-NB15 official partition. 'label' is already 0 (normal) / 1 (attack)."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    drop_cols = [c for c in ["id", "attack_cat", "label"] if c in train.columns]
    X_train, y_train = train.drop(columns=drop_cols), train["label"].astype(int)
    X_test, y_test = test.drop(columns=drop_cols), test["label"].astype(int)
    return X_train, y_train, X_test, y_test


def load_nsl(train_path, test_path):
    """NSL-KDD. Any label other than 'normal' is treated as an attack (1)."""
    train = pd.read_csv(train_path, header=None, names=NSL_COLUMNS)
    test = pd.read_csv(test_path, header=None, names=NSL_COLUMNS)
    y_train = (train["label"].str.strip().str.lower() != "normal").astype(int)
    y_test = (test["label"].str.strip().str.lower() != "normal").astype(int)
    X_train = train.drop(columns=["label", "difficulty"])
    X_test = test.drop(columns=["label", "difficulty"])
    return X_train, y_train, X_test, y_test


# ----------------------------------------------------------------------------
# 2. Models and preprocessing
# ----------------------------------------------------------------------------
def build_preprocessor(X):
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


def build_models():
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=100,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    else:
        print("[WARN] xgboost not installed; using HistGradientBoosting instead.")
        models["XGBoost (fallback: HistGB)"] = HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        )
    return models


# ----------------------------------------------------------------------------
# 3. Experiment for one dataset
# ----------------------------------------------------------------------------
def run_experiment(name, X_train, y_train, X_test, y_test, out_dir):
    print(f"\n=== Dataset: {name} ===")
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    print("Train class balance (0=normal, 1=attack):")
    print(y_train.value_counts().to_dict())

    rows, roc_data, fitted = [], {}, {}
    for model_name, model in build_models().items():
        pipe = Pipeline(
            [("prep", build_preprocessor(X_train)), ("clf", model)]
        )
        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_time = time.time() - t0

        t0 = time.time()
        y_pred = pipe.predict(X_test)
        pred_time = time.time() - t0

        if hasattr(pipe, "predict_proba"):
            y_score = pipe.predict_proba(X_test)[:, 1]
        else:
            y_score = pipe.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_data[model_name] = (fpr, tpr)

        rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_score),
                "Train time (s)": train_time,
                "Predict time (s)": pred_time,
            }
        )
        fitted[model_name] = (pipe, y_pred)
        print(f"  done: {model_name:<28} F1={rows[-1]['F1-score']:.4f}")

    results = pd.DataFrame(rows).round(4)
    results.to_csv(os.path.join(out_dir, f"results_{name}.csv"), index=False)
    print("\n" + results.to_string(index=False))

    # --- Chart 1: metric comparison -------------------------------------
    metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    melted = results.melt(id_vars="Model", value_vars=metrics,
                          var_name="Metric", value_name="Score")
    plt.figure(figsize=(11, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model")
    plt.ylim(0, 1.05)
    plt.title(f"Model comparison on {name}")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"metrics_{name}.png"), dpi=200)
    plt.close()

    # --- Chart 2: ROC curves --------------------------------------------
    plt.figure(figsize=(6, 5))
    for model_name, (fpr, tpr) in roc_data.items():
        auc_val = results.loc[results.Model == model_name, "ROC-AUC"].iloc[0]
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"ROC curves on {name}")
    plt.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"roc_{name}.png"), dpi=200)
    plt.close()

    # --- Chart 3: confusion matrix of best model by F1 ------------------
    best_name = results.sort_values("F1-score", ascending=False).iloc[0]["Model"]
    cm = confusion_matrix(y_test, fitted[best_name][1])
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Attack"],
                yticklabels=["Normal", "Attack"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion matrix: {best_name}\n({name})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"confusion_matrix_{name}.png"), dpi=200)
    plt.close()

    # --- Chart 4: Random Forest feature importance ----------------------
    rf_pipe = fitted["Random Forest"][0]
    feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["clf"].feature_importances_
    top = np.argsort(importances)[::-1][:15]
    plt.figure(figsize=(7, 5))
    sns.barplot(x=importances[top], y=[feat_names[i] for i in top],
                color="steelblue")
    plt.xlabel("Importance")
    plt.title(f"Top 15 features (Random Forest) - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"feature_importance_{name}.png"), dpi=200)
    plt.close()

    print(f"\nBest model on {name} by F1-score: {best_name}")
    print(f"Charts and CSV saved in: {out_dir}")
    return results


# ----------------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unsw-train")
    ap.add_argument("--unsw-test")
    ap.add_argument("--nsl-train")
    ap.add_argument("--nsl-test")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ran = False

    if args.unsw_train and args.unsw_test:
        data = load_unsw(args.unsw_train, args.unsw_test)
        run_experiment("UNSW-NB15", *data, args.out)
        ran = True
    if args.nsl_train and args.nsl_test:
        data = load_nsl(args.nsl_train, args.nsl_test)
        run_experiment("NSL-KDD", *data, args.out)
        ran = True

    if not ran:
        ap.error("Provide at least one dataset: --unsw-train/--unsw-test "
                 "and/or --nsl-train/--nsl-test")


if __name__ == "__main__":
    main()
