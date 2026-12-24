"""Model karşılaştırma ve hata analizi grafikleri."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRIMARY_BLUE = "#013BA6"
ACCENT_GREEN = "#009640"
LIGHT_BLUE = "#4A7FD8"


def plot_classification_results(
    title: str,
    results_df: pd.DataFrame,
    cm: np.ndarray,
    labels: list[int],
    best_model: str,
    output_path: Path,
) -> None:
    """Accuracy / F1 karşılaştırması ve en iyi modelin karmaşıklık matrisini kaydeder."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.patch.set_facecolor("white")

    x = np.arange(len(results_df))
    w = 0.26
    ax = axes[0]
    b1 = ax.bar(x - w, results_df["Accuracy"], width=w, color=PRIMARY_BLUE, label="Accuracy")
    b2 = ax.bar(x, results_df["F1"], width=w, color=ACCENT_GREEN, label="F1 Skoru")
    b3 = ax.bar(
        x + w,
        results_df["CV_F1_Mean"],
        width=w,
        yerr=results_df["CV_F1_Std"],
        capsize=3,
        color=LIGHT_BLUE,
        label="5-Fold CV F1",
    )
    ax.set_ylim(0, 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], rotation=10, fontsize=8.5)
    ax.set_ylabel("Skor")
    ax.set_title(f"{title}\nModel Performans Karşılaştırması", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, frameon=False)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    for bar, std in zip(b3, results_df["CV_F1_Std"]):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + std + 0.022, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax2 = axes[1]
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks(range(len(labels)))
    ax2.set_yticks(range(len(labels)))
    ax2.set_xticklabels([f"Sınıf {l}" for l in labels], fontsize=9)
    ax2.set_yticklabels([f"Sınıf {l}" for l in labels], fontsize=9)
    ax2.set_xlabel("Tahmin Edilen")
    ax2.set_ylabel("Gerçek")
    ax2.set_title(f"Karmaşıklık Matrisi\n({best_model})", fontsize=11, fontweight="bold")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "#111827",
                fontsize=11, fontweight="bold",
            )
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_regression_results(
    title: str,
    results_df: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    best_model: str,
    output_path: Path,
) -> None:
    """R² karşılaştırması ve en iyi modelin gerçek vs tahmin grafiğini kaydeder."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.patch.set_facecolor("white")

    x = np.arange(len(results_df))
    w = 0.34
    ax = axes[0]
    b1 = ax.bar(x - w / 2, results_df["R2"], width=w, color=PRIMARY_BLUE, label="Test R²")
    b2 = ax.bar(
        x + w / 2,
        results_df["CV_R2_Mean"],
        width=w,
        yerr=results_df["CV_R2_Std"],
        capsize=3,
        color=ACCENT_GREEN,
        label="5-Fold CV R²",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], rotation=12, fontsize=8.5)
    ax.set_ylabel("R² Skoru")
    max_top = float((results_df["CV_R2_Mean"] + results_df["CV_R2_Std"]).max())
    ax.set_ylim(0, max(1.12, max_top + 0.14, float(results_df["R2"].max()) + 0.14))
    ax.set_title(f"{title}\nR² Karşılaştırması", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    for bar, std in zip(b2, results_df["CV_R2_Std"]):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + std + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax2 = axes[1]
    ax2.scatter(y_test, y_pred, color=PRIMARY_BLUE, alpha=0.72, edgecolors="white", linewidth=0.6, s=46)
    low = min(float(y_test.min()), float(y_pred.min()))
    high = max(float(y_test.max()), float(y_pred.max()))
    ax2.plot([low, high], [low, high], "--", color=ACCENT_GREEN, linewidth=1.8, label="İdeal Doğru (y = x)")
    ax2.set_xlabel("Gerçek Değer")
    ax2.set_ylabel("Tahmin Edilen Değer")
    ax2.set_title(f"Gerçek vs. Tahmin\n({best_model})", fontsize=11, fontweight="bold")
    ax2.grid(linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
