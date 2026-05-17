"""
main.py  —  Run the complete Last-Mile Logistics ML Lifecycle
=============================================================
Usage:
    python main.py                   # use city in config.py
    python main.py --city "Rome, Italy"
    python main.py --city "Paris, France" --k 6
    python main.py --no-cache        # force re-download from OSM

Phases executed:
    1  Business Understanding   (printed summary)
    2  Data Acquisition         (OSMnx → real street nodes + land use)
    3  Exploratory Data Analysis (figures/01_eda.png)
    4  Preprocessing             (scaling, binning, encoding)
    5  CLARANS Clustering        (figures/02_clarans.png, 03_convergence.png)
    6  Decision Tree Profiling   (rules printed to console)
    7  Evaluation                (figures/04_evaluation.png)
    8  Export                    (outputs/hub_summary.csv, deliveries.csv)
"""

import argparse, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Last-Mile Logistics Optimizer")
parser.add_argument("--city",     type=str, default=None,
                    help="City name for OSM (e.g. 'Milan, Italy')")
parser.add_argument("--k",        type=int, default=None,
                    help="Number of Micro-Hubs (overrides config.py)")
parser.add_argument("--no-cache", action="store_true",
                    help="Force re-download from OSM (ignore cached CSV)")
args = parser.parse_args()

# Apply CLI overrides before importing config-dependent modules
import config
if args.city: config.CITY    = args.city
if args.k:    config.K_HUBS  = args.k

from config import (CITY, K_HUBS, N_DELIVERIES, RANDOM_SEED,
                    OUTPUT_DIR, DATA_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

from src.data_acquisition      import load_or_fetch
from src.preprocessing         import preprocess
from src.clarans               import clarans
from src.decision_tree_profiler import train_and_evaluate
from src.visualisation         import (plot_eda, plot_clarans,
                                        plot_convergence, plot_evaluation)


# ─────────────────────────────────────────────────────────────────────────────
def separator(title: str):
    print(f"\n{'─'*65}")
    print(f"  {title}")
    print(f"{'─'*65}")


# ── PHASE 1: Business Understanding ──────────────────────────────────────────
print("=" * 65)
print("  LAST-MILE LOGISTICS OPTIMIZATION")
print("  Full Machine Learning Lifecycle")
print("=" * 65)
print(f"""
[PHASE 1] Business Understanding
  Problem  : Heavy trucks cannot efficiently serve dense city streets.
  Goal     : Find optimal Micro-Hub locations (real GPS points) for
             transferring goods to electric bikes / cargo couriers.
  City     : {CITY}
  Hubs (k) : {K_HUBS}

  Pipeline :
    CLARANS → find {K_HUBS} medoid hubs (real reachable locations)
    Decision Tree → profile each zone for city planners
""")

# ── PHASE 2: Data Acquisition ─────────────────────────────────────────────────
separator("PHASE 2 — Data Acquisition (OpenStreetMap)")
df_raw = load_or_fetch(city=CITY, n=N_DELIVERIES, seed=RANDOM_SEED,
                        cache=not args.no_cache)
print(f"\n  Dataset shape        : {df_raw.shape}")
print(f"  Missing values       : {df_raw.isnull().sum().sum()}")
print(f"  Land use breakdown:\n{df_raw['land_use'].value_counts().to_string()}")

# ── PHASE 3: EDA ──────────────────────────────────────────────────────────────
separator("PHASE 3 — Exploratory Data Analysis")
# Need land_enc for the scatter colour — add it temporarily for plotting
df_raw["land_enc"] = pd.factorize(df_raw["land_use"])[0]
plot_eda(df_raw)

# ── PHASE 4: Preprocessing ────────────────────────────────────────────────────
separator("PHASE 4 — Preprocessing")
df, artifacts = preprocess(df_raw)

# ── PHASE 5: CLARANS ─────────────────────────────────────────────────────────
separator(f"PHASE 5 — CLARANS (k={K_HUBS})")
data_scaled = df[["lat_s", "lon_s"]].values
result = clarans(data_scaled, num_clusters=K_HUBS, verbose=True)

df["cluster"]    = result["labels"]
medoid_indices   = result["medoid_indices"]
medoid_coords    = df.iloc[medoid_indices][["lat", "lon"]].values
sil_score        = silhouette_score(data_scaled, result["labels"])

print(f"\n  Best total cost      : {result['best_cost']:.4f}")
print(f"  Silhouette Score     : {sil_score:.4f}  (>0.30 = well-defined)")
print(f"\n  Micro-Hub GPS coordinates:")
for i, (lat, lon) in enumerate(medoid_coords):
    n = (df["cluster"] == i).sum()
    lu = df.loc[df["cluster"] == i, "land_use"].mode()[0]
    print(f"    Hub {i} ({lu:12s}): {lat:.6f}, {lon:.6f}  "
          f"({n} deliveries)  → maps.google.com/?q={lat:.6f},{lon:.6f}")

plot_clarans(df, medoid_coords, data_scaled, result["labels"], sil_score)
plot_convergence(result["cost_history"], result["best_cost"])

# ── PHASE 6: Decision Tree Profiling ─────────────────────────────────────────
separator("PHASE 6 — Decision Tree Zone Profiling")
dt_results = train_and_evaluate(df)

# ── PHASE 7: Evaluation figures ───────────────────────────────────────────────
separator("PHASE 7 — Evaluation Figures")
plot_evaluation(df, dt_results)

# ── PHASE 8: Export results ───────────────────────────────────────────────────
separator("PHASE 8 — Export")

# Full processed dataset
df_out = df[["lat", "lon", "land_use", "road_accessibility",
             "package_volume", "time_window_hr", "cluster"]].copy()
deliveries_path = os.path.join(OUTPUT_DIR, "deliveries.csv")
df_out.to_csv(deliveries_path, index=False)
print(f"  Deliveries CSV → {deliveries_path}")

# Hub summary with Google Maps links
hub_rows = []
for i in range(K_HUBS):
    mask = df["cluster"] == i
    lat, lon = medoid_coords[i]
    hub_rows.append({
        "hub_id":          i,
        "lat":             round(lat, 6),
        "lon":             round(lon, 6),
        "google_maps":     f"https://maps.google.com/?q={lat:.6f},{lon:.6f}",
        "deliveries":      int(mask.sum()),
        "avg_volume":      round(df.loc[mask, "package_volume"].mean(), 1),
        "avg_access":      round(df.loc[mask, "road_accessibility"].mean(), 3),
        "dominant_landuse":df.loc[mask, "land_use"].mode()[0],
    })
summary_df = pd.DataFrame(hub_rows)
summary_path = os.path.join(OUTPUT_DIR, "hub_summary.csv")
summary_df.to_csv(summary_path, index=False)
print(f"  Hub summary CSV  → {summary_path}")
print(f"\n{summary_df.to_string(index=False)}")

# ── Final metrics ─────────────────────────────────────────────────────────────
cv = dt_results["cv_scores"]
print(f"""
{'='*65}
  RESULTS SUMMARY
{'='*65}
  City                     : {CITY}
  Deliveries               : {len(df):,}
  Micro-Hubs identified    : {K_HUBS}

  CLARANS best cost        : {result['best_cost']:.4f}
  Silhouette Coefficient   : {sil_score:.4f}   (threshold 0.30 ✓ if > 0.30)

  Decision Tree CV Acc.    : {cv.mean():.3f} ± {cv.std():.3f}
  Decision Tree Test Acc.  : {(dt_results['y_pred'] == dt_results['y_test']).mean():.3f}

  Outputs saved to         : {OUTPUT_DIR}/
    01_eda.png
    02_clarans.png
    03_convergence.png
    04_evaluation.png
    deliveries.csv
    hub_summary.csv
{'='*65}
""")
