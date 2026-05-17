"""
src/decision_tree_profiler.py
==============================
Phase 6 — Decision Tree zone profiling.

After CLARANS assigns each delivery to a Micro-Hub cluster, this module
trains a Decision Tree to explain WHY each location belongs to each hub.

Why a Decision Tree (not SVM, KNN, or a neural network)?
─────────────────────────────────────────────────────────
City planners are non-technical stakeholders. They need to understand
the rules so they can apply them to new locations without re-running
the model. A Decision Tree produces human-readable IF-THEN rules
directly — no black-box interpretability tooling required.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                              ConfusionMatrixDisplay)
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (K_HUBS, DT_MAX_DEPTH, DT_MIN_LEAF, DT_CRITERION,
                    DT_CV_FOLDS, DT_TEST_SIZE, RANDOM_SEED)


FEATURE_COLS  = ["land_enc", "road_accessibility", "package_volume",
                  "time_window_hr", "vol_enc", "access_enc"]
FEATURE_NAMES = ["Land Use", "Road Accessibility", "Pkg Volume",
                 "Time Window", "Vol Category", "Access Tier"]


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """
    Train a Decision Tree on cluster labels produced by CLARANS.

    Returns
    -------
    {
        "model"         : fitted DecisionTreeClassifier,
        "X_test"        : test features,
        "y_test"        : true labels,
        "y_pred"        : predicted labels,
        "cv_scores"     : 5-fold cross-validation accuracy array,
        "importances"   : feature importance array,
        "report"        : classification report string,
        "rules"         : human-readable tree rules string,
    }
    """
    X = df[FEATURE_COLS].values
    y = df["cluster"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size   = DT_TEST_SIZE,
        random_state= RANDOM_SEED,
        stratify    = y,
    )

    model = DecisionTreeClassifier(
        max_depth      = DT_MAX_DEPTH,
        min_samples_leaf= DT_MIN_LEAF,
        criterion      = DT_CRITERION,
        random_state   = RANDOM_SEED,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cv_scores = cross_val_score(model, X, y, cv=DT_CV_FOLDS, scoring="accuracy")

    target_names = [f"Hub-{i}" for i in range(K_HUBS)]
    report = classification_report(y_test, y_pred, target_names=target_names)
    rules  = export_text(model, feature_names=FEATURE_NAMES)

    print(f"  Train / Test split : {len(X_train)} / {len(X_test)}")
    print(f"  5-fold CV accuracy : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"  Test accuracy      : {(y_pred == y_test).mean():.3f}\n")
    print("  Classification Report:\n", report)
    print("  Decision Tree Rules:\n", rules)

    return {
        "model":       model,
        "X_test":      X_test,
        "y_test":      y_test,
        "y_pred":      y_pred,
        "cv_scores":   cv_scores,
        "importances": model.feature_importances_,
        "report":      report,
        "rules":       rules,
    }
