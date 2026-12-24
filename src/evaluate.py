"""Model değerlendirme metrikleri ve çapraz doğrulama yardımcıları."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split


def evaluate_classification(
    models: Dict[str, object],
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> Tuple[pd.DataFrame, dict]:
    """Sınıflandırma modellerini hold-out ve katmanlı k-katlı CV ile değerlendirir."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    rows = []
    fitted_models = {}
    best_name, best_key, best_preds = None, (-1.0, -1.0), None

    for name, model in models.items():
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="f1")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        rows.append({
            "Model": name,
            "Accuracy": round(float(acc), 4),
            "F1": round(float(f1), 4),
            "CV_F1_Mean": round(float(np.mean(cv_scores)), 4),
            "CV_F1_Std": round(float(np.std(cv_scores)), 4),
        })
        fitted_models[name] = model

        key = (round(float(f1), 6), round(float(acc), 6))
        if key > best_key:
            best_name, best_key, best_preds = name, key, preds

    results_df = pd.DataFrame(rows).sort_values(by="F1", ascending=False).reset_index(drop=True)
    labels = sorted(y.unique().tolist())
    artifacts = {
        "best_model": best_name,
        "labels": [int(x) for x in labels],
        "confusion_matrix": confusion_matrix(y_test, best_preds, labels=labels),
        "fitted_models": fitted_models,
        "y_test": y_test.to_numpy(),
        "y_pred_best": best_preds,
    }
    return results_df, artifacts


def evaluate_regression(
    models: Dict[str, object],
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> Tuple[pd.DataFrame, dict]:
    """Regresyon modellerini hold-out ve k-katlı CV ile değerlendirir."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    rows = []
    fitted_models = {}
    best_name, best_r2, best_preds = None, float("-inf"), None

    for name, model in models.items():
        cv_r2 = cross_val_score(model, X, y, cv=cv, scoring="r2")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        rows.append({
            "Model": name,
            "MAE": round(float(mae), 2),
            "R2": round(float(r2), 4),
            "CV_R2_Mean": round(float(np.mean(cv_r2)), 4),
            "CV_R2_Std": round(float(np.std(cv_r2)), 4),
        })
        fitted_models[name] = model

        if r2 > best_r2:
            best_name, best_r2, best_preds = name, float(r2), preds

    results_df = pd.DataFrame(rows).sort_values(by="R2", ascending=False).reset_index(drop=True)
    artifacts = {
        "best_model": best_name,
        "fitted_models": fitted_models,
        "y_test": y_test.to_numpy(),
        "y_pred_best": best_preds,
    }
    return results_df, artifacts
