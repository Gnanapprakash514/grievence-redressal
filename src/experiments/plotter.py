"""Publication-grade visualizer generating and saving all required figures to reports/figures/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List
from src.config import FIGURES_DIR, DEPARTMENTS, PRIORITY_LEVELS, LANGUAGES

# Styling defaults
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

def plot_model_comparison(results_summary: Dict[str, Dict], out_name: str = "model_comparison.png"):
    """Plots model comparison bar chart with mean +/- std error bars across 3 seeds."""
    models = list(results_summary.keys())
    means = [results_summary[m]["macro_f1_mean"] for m in models]
    stds = [results_summary[m]["macro_f1_std"] for m in models]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#4e79a7", "#59a14f", "#edc949", "#e15759", "#76b7b2", "#b07aa1", "#ff9da7"]
    bar_colors = [colors[i % len(colors)] for i in range(len(models))]
    
    bars = ax.bar(models, means, yerr=stds, capsize=5, color=bar_colors, alpha=0.9, edgecolor="#333333")
    ax.set_ylabel("Macro-F1 (Mean ± Std)", fontsize=11, fontweight="bold")
    ax.set_title("Model Architecture Comparison Across 3 Random Seeds", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0.0, 1.05)
    plt.xticks(rotation=20, ha="right", fontsize=10)

    for bar, mean, std in zip(bars, means, stds):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + std + 0.02, f"{mean:.3f}±{std:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / out_name, dpi=300)
    plt.close(fig)

def plot_confusion_matrix(cm_data: List[List[int]], labels: List[str], title: str, out_name: str):
    """Plots normalized confusion matrix heatmap."""
    cm = np.array(cm_data, dtype=float)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-12)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=True, ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / out_name, dpi=300)
    plt.close(fig)

def plot_language_department_heatmap(matrix_data: Dict[str, Dict[str, float]], out_name: str = "language_department_heatmap.png"):
    """Plots 2D heatmap: Language x Department F1."""
    df_matrix = pd.DataFrame(matrix_data).T  # rows: language, cols: department
    df_matrix = df_matrix[DEPARTMENTS]       # preserve standard ordering

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.heatmap(df_matrix, annot=True, fmt=".2f", cmap="YlGnBu", cbar=True, ax=ax, linewidths=0.5)
    ax.set_xlabel("Civic Department", fontsize=11, fontweight="bold")
    ax.set_ylabel("Language Code", fontsize=11, fontweight="bold")
    ax.set_title("Performance Disaggregation: Language × Department Macro-F1", fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / out_name, dpi=300)
    plt.close(fig)

def plot_reliability_diagram(bins_uncal: List[Dict], bins_cal: List[Dict], ece_uncal: float, ece_cal: float, out_name: str = "reliability_diagram.png"):
    """Plots reliability diagram comparing before and after temperature scaling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    # Uncalibrated
    confs1 = [b["confidence"] for b in bins_uncal if b["count"] > 0]
    accs1 = [b["accuracy"] for b in bins_uncal if b["count"] > 0]
    ax1.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax1.bar([b["bin_center"] for b in bins_uncal if b["count"] > 0], accs1, width=0.08, alpha=0.6, color="#e15759", label="Empirical Accuracy", edgecolor="#333333")
    ax1.plot(confs1, accs1, "ro-", linewidth=1.5)
    ax1.set_title(f"Before Calibration (ECE = {ece_uncal:.4f})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Predicted Confidence", fontsize=10)
    ax1.set_ylabel("Empirical Accuracy", fontsize=10)
    ax1.legend(loc="upper left")

    # Calibrated
    confs2 = [b["confidence"] for b in bins_cal if b["count"] > 0]
    accs2 = [b["accuracy"] for b in bins_cal if b["count"] > 0]
    ax2.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax2.bar([b["bin_center"] for b in bins_cal if b["count"] > 0], accs2, width=0.08, alpha=0.6, color="#4e79a7", label="Empirical Accuracy", edgecolor="#333333")
    ax2.plot(confs2, accs2, "bo-", linewidth=1.5)
    ax2.set_title(f"After Temperature Scaling (ECE = {ece_cal:.4f})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Mean Predicted Confidence", fontsize=10)
    ax2.legend(loc="upper left")

    plt.suptitle("Reliability Calibration Diagrams", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / out_name, dpi=300)
    plt.close(fig)

def plot_selective_prediction(curve_points: List[Dict], chosen_threshold: float, out_name: str = "selective_prediction_curve.png"):
    """Plots accuracy vs coverage curve with marked review operating point."""
    coverages = [p["coverage"] * 100 for p in curve_points]
    accuracies = [p["accuracy"] * 100 for p in curve_points]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(coverages, accuracies, "o-", color="#2ca02c", linewidth=2.5, label="Selective Accuracy Curve")
    ax.axhline(95, color="red", linestyle="--", alpha=0.7, label="95% Target Accuracy Line")
    
    # Mark operating point
    chosen_pt = next((p for p in curve_points if abs(p["threshold"] - chosen_threshold) < 0.03), curve_points[0])
    ax.plot(chosen_pt["coverage"] * 100, chosen_pt["accuracy"] * 100, "r*", markersize=14, label=f"Operating Point (τ={chosen_threshold})")
    
    ax.set_xlabel("Coverage (% of complaints auto-routed)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Selective Routing Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("Selective Prediction: Accuracy vs. Coverage Tradeoff", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower left", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / out_name, dpi=300)
    plt.close(fig)

def plot_latency_breakdown(stages_data: Dict[str, Dict], out_name: str = "latency_breakdown.png"):
    """Plots p50 and p95 CPU latency per stage."""
    stages = [s.replace("_ms", "").replace("_", " ").title() for s in stages_data.keys() if s != "total_ms"]
    raw_keys = [s for s in stages_data.keys() if s != "total_ms"]
    p50_vals = [stages_data[k]["p50_ms"] for k in raw_keys]
    p95_vals = [stages_data[k]["p95_ms"] for k in raw_keys]

    x = np.arange(len(stages))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, p50_vals, width, label="p50 Latency (ms)", color="#4e79a7", alpha=0.9)
    ax.bar(x + width/2, p95_vals, width, label="p95 Latency (ms)", color="#f28e2b", alpha=0.9)
    
    ax.set_ylabel("Latency (milliseconds on CPU)", fontsize=11, fontweight="bold")
    ax.set_title("Inference Latency Profile by Pipeline Stage (CPU)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=20, ha="right", fontsize=10)
    ax.legend(fontsize=10)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / out_name, dpi=300)
    plt.close(fig)

def plot_training_curves(history: Dict[str, List[float]], out_name: str = "training_curves.png"):
    """Plots train loss, val loss, and val accuracy across epochs."""
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(epochs, history["train_loss"], "b-o", label="Training Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r--s", label="Validation Loss", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Loss (Cross-Entropy)", fontsize=10, fontweight="bold")
    ax1.set_title("Training and Validation Loss", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right")

    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "g-^", label="Validation Accuracy (%)", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.set_title("Validation Accuracy Across Epochs", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower right")

    plt.suptitle("Model Optimization Learning Curves", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / out_name, dpi=300)
    plt.close(fig)
