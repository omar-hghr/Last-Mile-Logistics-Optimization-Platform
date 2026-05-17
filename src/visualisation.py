"""
src/visualisation.py
====================
Phases 3, 6, 7 — All figure generation in one place.

Each function saves a PNG to outputs/ and returns the file path.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.metrics import silhouette_samples, confusion_matrix
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import K_HUBS, HUB_COLORS, CITY, OUTPUT_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)
BG    = "#0f1117"
BG2   = "#1a1d27"
MUTED = "#aaaaaa"


def _ax_dark(ax, title: str):
    ax.set_facecolor(BG2)
    ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
    ax.tick_params(colors=MUTED, labelsize=9)
    for sp in ax.spines.values():
        sp.set_color("#333333")
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


# ── Figure 1: EDA ─────────────────────────────────────────────────────────────

def plot_eda(df: pd.DataFrame) -> str:
    lu_unique = df["land_use"].unique()
    lu_colors = {lu: HUB_COLORS[i % len(HUB_COLORS)] for i, lu in enumerate(lu_unique)}

    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    gs  = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38,
                   left=0.07, right=0.96, top=0.90, bottom=0.10)

    # Coordinate scatter
    ax1 = fig.add_subplot(gs[0, :2])
    for lu, grp in df.groupby("land_use"):
        ax1.scatter(grp.lon, grp.lat, c=lu_colors[lu], s=10,
                    alpha=0.55, label=lu, edgecolors="none")
    _ax_dark(ax1, f"Delivery Coordinate Map — {CITY}")
    ax1.set_xlabel("Longitude"); ax1.set_ylabel("Latitude")
    ax1.legend(loc="lower right", fontsize=7, framealpha=0.3,
               labelcolor="#ccc", facecolor="#111")

    # Average volume per land use
    ax2 = fig.add_subplot(gs[0, 2])
    order = df.groupby("land_use")["package_volume"].mean().sort_values()
    ax2.barh(range(len(order)), order.values,
             color=[lu_colors[k] for k in order.index], alpha=0.9)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([x[:18] for x in order.index], fontsize=8)
    _ax_dark(ax2, "Avg Package Volume"); ax2.set_xlabel("Packages")

    # Volume histogram
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(df["package_volume"], bins=30, color="#3B8BD4",
             alpha=0.85, edgecolor="none")
    ax3.axvline(df["package_volume"].mean(), color="#EF9F27", lw=1.5,
                linestyle="--", label=f"Mean {df.package_volume.mean():.0f}")
    _ax_dark(ax3, "Package Volume Distribution")
    ax3.set_xlabel("Volume"); ax3.set_ylabel("Count")
    ax3.legend(fontsize=8, framealpha=0.3, labelcolor="#ccc", facecolor="#111")

    # Accessibility vs volume scatter
    ax4 = fig.add_subplot(gs[1, 1])
    sc = ax4.scatter(df["road_accessibility"], df["package_volume"],
                     c=df["land_enc"] if "land_enc" in df.columns
                       else pd.factorize(df["land_use"])[0],
                     cmap="plasma", s=8, alpha=0.45)
    _ax_dark(ax4, "Accessibility vs Volume")
    ax4.set_xlabel("Road Accessibility"); ax4.set_ylabel("Package Volume")
    plt.colorbar(sc, ax=ax4, label="Land Use Code").ax.yaxis.label.set_color(MUTED)

    # Land use pie
    ax5 = fig.add_subplot(gs[1, 2])
    counts = df["land_use"].value_counts()
    ax5.pie(counts.values, labels=counts.index,
            autopct="%1.0f%%",
            colors=[lu_colors[k] for k in counts.index],
            startangle=140, pctdistance=0.78,
            textprops={"color": "#ccc", "fontsize": 8})
    ax5.set_title("Land Use Mix", color="white", fontsize=11, fontweight="bold")
    ax5.set_facecolor(BG2)

    fig.suptitle("Exploratory Data Analysis", color="white",
                 fontsize=14, fontweight="bold", y=0.96)
    path = os.path.join(OUTPUT_DIR, "01_eda.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")
    return path


# ── Figure 2: CLARANS cluster map + silhouette ────────────────────────────────

def plot_clarans(df: pd.DataFrame, medoid_coords: np.ndarray,
                 data_scaled: np.ndarray, labels: np.ndarray,
                 sil_score: float) -> str:
    from sklearn.metrics import silhouette_samples
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor=BG)

    # Cluster map
    ax = axes[0]; ax.set_facecolor(BG2)
    for c in range(K_HUBS):
        mask = df["cluster"] == c
        ax.scatter(df.loc[mask, "lon"], df.loc[mask, "lat"],
                   c=HUB_COLORS[c], s=10, alpha=0.55,
                   label=f"Cluster {c}", edgecolors="none")
    ax.scatter(medoid_coords[:, 1], medoid_coords[:, 0],
               c="white", s=220, zorder=5, marker="*",
               edgecolors="#FFD700", linewidths=1.2, label="Micro-Hub")
    _ax_dark(ax, f"CLARANS Clusters + Micro-Hubs — {CITY}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.3,
              labelcolor="#ccc", facecolor="#111")

    # Silhouette plot
    ax2 = axes[1]; ax2.set_facecolor(BG2)
    sil_vals = silhouette_samples(data_scaled, labels)
    y_lower  = 10
    for c in range(K_HUBS):
        c_sil   = np.sort(sil_vals[labels == c])
        y_upper = y_lower + len(c_sil)
        ax2.fill_betweenx(np.arange(y_lower, y_upper), 0, c_sil,
                          facecolor=HUB_COLORS[c], alpha=0.85)
        ax2.text(-0.04, y_lower + len(c_sil) / 2, f"C{c}",
                 ha="right", va="center", color=HUB_COLORS[c], fontsize=9)
        y_lower = y_upper + 10
    ax2.axvline(sil_score, color="#FFD700", linestyle="--", lw=1.5,
                label=f"Avg = {sil_score:.3f}")
    _ax_dark(ax2, "Silhouette Analysis")
    ax2.set_xlabel("Silhouette coefficient"); ax2.set_ylabel("Cluster")
    ax2.legend(fontsize=9, framealpha=0.3, labelcolor="#ccc", facecolor="#111")

    fig.suptitle("CLARANS Results", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "02_clarans.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")
    return path


# ── Figure 3: Cost convergence ────────────────────────────────────────────────

def plot_convergence(cost_history: list, best_cost: float) -> str:
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=BG)
    ax.plot(cost_history, color="#3B8BD4", lw=1.5, alpha=0.9)
    ax.axhline(best_cost, color="#EF9F27", lw=1.2, linestyle="--",
               label=f"Best cost = {best_cost:.4f}")
    _ax_dark(ax, "CLARANS Cost Convergence")
    ax.set_xlabel("Iteration"); ax.set_ylabel("Total cost (sum of distances)")
    ax.legend(framealpha=0.3, labelcolor="#ccc", facecolor="#111")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "03_convergence.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")
    return path


# ── Figure 4: Evaluation dashboard ───────────────────────────────────────────

def plot_evaluation(df: pd.DataFrame, dt_results: dict) -> str:
    importances = dt_results["importances"]
    cv_scores   = dt_results["cv_scores"]
    y_test      = dt_results["y_test"]
    y_pred      = dt_results["y_pred"]

    from config import FEATURE_COLS
    FEAT_NAMES = ["Land Use", "Road Access", "Pkg Volume",
                  "Time Window", "Vol Category", "Access Tier"]

    fig = plt.figure(figsize=(16, 12), facecolor=BG)
    gs  = GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.40,
                   left=0.07, right=0.97, top=0.91, bottom=0.08)

    # Feature importances
    ax1 = fig.add_subplot(gs[0, :2]); ax1.set_facecolor(BG2)
    idx  = np.argsort(importances)
    bars = ax1.barh(np.array(FEAT_NAMES)[idx], importances[idx],
                    color="#3B8BD4", alpha=0.9)
    for bar in bars:
        ax1.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                 f"{bar.get_width():.3f}", va="center", color=MUTED, fontsize=9)
    _ax_dark(ax1, "Feature Importances (Gini)")
    ax1.set_xlabel("Gini Importance")

    # Confusion matrix
    ax2 = fig.add_subplot(gs[0, 2]); ax2.set_facecolor(BG2)
    cm_ = confusion_matrix(y_test, y_pred)
    ax2.imshow(cm_, cmap="Blues")
    tl  = [f"Hub-{i}" for i in range(K_HUBS)]
    ax2.set_xticks(range(K_HUBS)); ax2.set_yticks(range(K_HUBS))
    ax2.set_xticklabels(tl, rotation=45, fontsize=8, color=MUTED)
    ax2.set_yticklabels(tl, fontsize=8, color=MUTED)
    for i in range(K_HUBS):
        for j in range(K_HUBS):
            ax2.text(j, i, cm_[i, j], ha="center", va="center",
                     color="white" if cm_[i, j] > cm_.max() / 2 else "#ccc",
                     fontsize=9, fontweight="bold")
    _ax_dark(ax2, "Confusion Matrix")

    # CV bars
    ax3 = fig.add_subplot(gs[1, 0]); ax3.set_facecolor(BG2)
    ax3.bar(range(1, 6), cv_scores, color=HUB_COLORS[:5], alpha=0.9)
    ax3.axhline(cv_scores.mean(), color="#FFD700", lw=1.5, linestyle="--",
                label=f"Mean {cv_scores.mean():.3f}")
    _ax_dark(ax3, "5-Fold Cross-Validation")
    ax3.set_xlabel("Fold"); ax3.set_ylabel("Accuracy"); ax3.set_xticks(range(1, 6))
    ax3.legend(framealpha=0.3, labelcolor="#ccc", facecolor="#111")

    # Cluster profile bars
    ax4 = fig.add_subplot(gs[1, 1]); ax4.set_facecolor(BG2)
    stats = df.groupby("cluster").agg(
        pkg_vol=("package_volume", "mean"),
        access=("road_accessibility", "mean"),
        tw=("time_window_hr", "mean"),
    ).reset_index()
    x, w = np.arange(K_HUBS), 0.25
    for i, (col, lbl, c) in enumerate([
        ("pkg_vol", "Vol/3", "#3B8BD4"),
        ("access",  "Access×100", "#1D9E75"),
        ("tw",      "TimeWin×10", "#E85D24"),
    ]):
        scale = {"pkg_vol": 3, "access": 100, "tw": 10}[col]
        ax4.bar(x + (i - 1) * w, stats[col] / scale, w, label=lbl, color=c, alpha=0.85)
    _ax_dark(ax4, "Cluster Profiles (normalised)")
    ax4.set_xlabel("Cluster"); ax4.set_ylabel("Value")
    ax4.set_xticks(x); ax4.set_xticklabels([f"Hub {i}" for i in range(K_HUBS)],
                                             color=MUTED, fontsize=8)
    ax4.legend(fontsize=7, framealpha=0.3, labelcolor="#ccc", facecolor="#111")

    # Cluster size pie
    ax5 = fig.add_subplot(gs[1, 2]); ax5.set_facecolor(BG2)
    sizes = df["cluster"].value_counts().sort_index()
    ax5.pie(sizes.values,
            labels=[f"Hub {i}\n({v})" for i, v in zip(sizes.index, sizes.values)],
            colors=HUB_COLORS[:K_HUBS], startangle=120, autopct="%1.0f%%",
            pctdistance=0.75,
            textprops={"color": "#ccc", "fontsize": 8})
    ax5.set_title("Deliveries per Hub", color="white", fontsize=11, fontweight="bold")

    fig.suptitle("Decision Tree Profiling & Evaluation",
                 color="white", fontsize=14, fontweight="bold", y=0.97)
    path = os.path.join(OUTPUT_DIR, "04_evaluation.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")
    return path
