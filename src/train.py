"""Operasyonel Yapay Zeka — 3 veri kümesinde 9 model çalıştırma betiği.

Kullanım:
    python -m src.train
    python -m src.train --save-models
"""

import argparse
import json

import joblib
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import PROJECT_ROOT, load_dataset
from src.evaluate import evaluate_classification, evaluate_regression
from src.visualize import plot_classification_results, plot_regression_results


def build_models() -> dict:
    return {
        "restaurant_tip": {
            "Logistic Regression": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
            ),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
            "KNN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        },
        "firm_investment": {
            "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
            "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=42),
        },
        "school_achievement": {
            "Logistic Regression": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
            ),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
            "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
        },
    }


def run_all(save_models: bool = False) -> dict:
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    models_dir = PROJECT_ROOT / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    if save_models:
        models_dir.mkdir(parents=True, exist_ok=True)

    model_suites = build_models()
    figure_names = {
        "restaurant_tip": "restaurant_tip_comparison.png",
        "firm_investment": "firm_investment_regression.png",
        "school_achievement": "school_achievement_comparison.png",
    }

    summary = {"project": "Operasyonel Yapay Zeka", "datasets": {}}

    for key in ("restaurant_tip", "firm_investment", "school_achievement"):
        X, y, meta = load_dataset(key)
        models = model_suites[key]
        print(f"\n=== {meta['title']} ({meta['filename']}) ===")
        print(f"Boyut: {tuple(meta['shape'])} | Eksik değer: {meta['missing_values']}")

        if meta["task"] == "classification":
            results_df, artifacts = evaluate_classification(models, X, y)
            plot_classification_results(
                title=meta["title"],
                results_df=results_df,
                cm=artifacts["confusion_matrix"],
                labels=artifacts["labels"],
                best_model=artifacts["best_model"],
                output_path=figures_dir / figure_names[key],
            )
        else:
            results_df, artifacts = evaluate_regression(models, X, y)
            plot_regression_results(
                title=meta["title"],
                results_df=results_df,
                y_test=artifacts["y_test"],
                y_pred=artifacts["y_pred_best"],
                best_model=artifacts["best_model"],
                output_path=figures_dir / figure_names[key],
            )

        print(results_df.to_string(index=False))
        print(f"En iyi test modeli: {artifacts['best_model']}")

        if save_models:
            best_estimator = artifacts["fitted_models"][artifacts["best_model"]]
            joblib.dump(best_estimator, models_dir / f"{key}_best_model.joblib")

        summary["datasets"][key] = {
            "meta": meta,
            "best_model": artifacts["best_model"],
            "results": results_df.to_dict(orient="records"),
            "figure": f"reports/figures/{figure_names[key]}",
        }

    metrics_path = reports_dir / "metrics_summary.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSonuç özeti kaydedildi: {metrics_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Operasyonel Yapay Zeka model eğitim hattı")
    parser.add_argument("--save-models", action="store_true", help="En iyi modelleri models/ altına kaydeder.")
    args = parser.parse_args()
    run_all(save_models=args.save_models)


if __name__ == "__main__":
    main()
