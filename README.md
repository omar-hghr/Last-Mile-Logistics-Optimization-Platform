# Last-Mile Logistics Optimization
### CLARANS Clustering + Decision Tree Zone Profiling
**Full Machine Learning Lifecycle Project**

---

## What This Project Does

Heavy delivery trucks cannot efficiently serve dense urban streets. This project identifies
the optimal locations for **Micro-Hubs** — real physical spots where goods transfer from
trucks to electric cargo bikes or couriers — using real city data from OpenStreetMap.

**Two-stage ML pipeline:**
1. **CLARANS** (implemented from scratch) clusters thousands of real GPS delivery coordinates
   and finds *medoids* — actual street locations, not mathematical averages.
2. **Decision Tree** profiles each hub's service zone so city planners can understand
   *why* a location belongs to a given hub using plain IF-THEN rules.

---

## File Structure

```
last_mile_project/
│
├── main.py                     ← Run this. Executes the full ML lifecycle.
├── config.py                   ← All settings in one place (city, K, parameters)
├── requirements.txt            ← Python dependencies
├── README.md                   ← This file
│
├── src/                        ← Source modules (one per pipeline stage)
│   ├── __init__.py
│   ├── data_acquisition.py     ← Phase 2: OSMnx → real street nodes + land use
│   ├── preprocessing.py        ← Phase 4: scaling, binning, encoding
│   ├── clarans.py              ← Phase 5: CLARANS algorithm (from scratch)
│   ├── decision_tree_profiler.py ← Phase 6: Decision Tree training + rules
│   └── visualisation.py        ← Phases 3,6,7: all figures
│
├── data/                       ← Auto-created. Cached OSM CSVs go here.
│   └── deliveries_Milan_Italy.csv   (generated on first run)
│
└── outputs/                    ← Auto-created. All results go here.
    ├── 01_eda.png              ← EDA: coordinate map, distributions, land use
    ├── 02_clarans.png          ← Cluster map + silhouette analysis
    ├── 03_convergence.png      ← CLARANS cost convergence curve
    ├── 04_evaluation.png       ← Feature importances, confusion matrix, CV
    ├── deliveries.csv          ← Full processed dataset with cluster labels
    └── hub_summary.csv         ← One row per hub: GPS, volume, Google Maps link
```

---

## Installation

### Step 1 — Python version
Make sure you have **Python 3.9 or higher**:
```bash
python --version
```

### Step 2 — Create a virtual environment (recommended)
```bash
# Create
python -m venv venv

# Activate — macOS / Linux
source venv/bin/activate

# Activate — Windows
venv\Scripts\activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

This installs:

| Package | Version | Purpose |
|---|---|---|
| `numpy` | ≥ 1.24 | Array math, random sampling |
| `pandas` | ≥ 2.0 | DataFrames, CSV I/O |
| `scikit-learn` | ≥ 1.3 | Decision Tree, evaluation metrics |
| `osmnx` | ≥ 1.9 | Download real OpenStreetMap street networks |
| `geopandas` | ≥ 0.14 | Spatial join of land-use polygons onto nodes |
| `shapely` | ≥ 2.0 | Geometry operations (Point-in-Polygon) |
| `matplotlib` | ≥ 3.7 | All figures |
| `seaborn` | ≥ 0.13 | Statistical plot helpers |
| `jupyter` | ≥ 1.0 | Optional: run the notebook version |

> **Note on osmnx on Windows:** If you get a GDAL/Fiona error, install via conda instead:
> ```bash
> conda install -c conda-forge osmnx geopandas
> ```

---

## Running the Project

### Basic run (uses city in config.py)
```bash
python main.py
```

### Change city from the command line
```bash
python main.py --city "Rome, Italy"
python main.py --city "Paris, France"
python main.py --city "Amsterdam, Netherlands"
python main.py --city "Manhattan, New York, USA"
python main.py --city "Barcelona, Spain"
python main.py --city "Berlin, Germany"
python main.py --city "London, United Kingdom"
python main.py --city "Tokyo, Japan"
```

### Change number of hubs
```bash
python main.py --city "Milan, Italy" --k 6
```

### Force re-download from OSM (ignore cached data)
```bash
python main.py --no-cache
```

---

## Configuring the Project

Open `config.py` to change any setting without touching the code:

```python
CITY             = "Milan, Italy"   # target city
K_HUBS           = 5                # number of Micro-Hubs
N_DELIVERIES     = 1200             # delivery points to sample
CLARANS_LOCAL    = 4                # CLARANS restart count
CLARANS_MAXNEIGH = 25               # CLARANS max neighbour attempts
DT_MAX_DEPTH     = 5                # Decision Tree max depth
```

---

## ML Lifecycle Phases

| Phase | File | What happens |
|---|---|---|
| 1 Business Understanding | `main.py` | Problem framing printed to console |
| 2 Data Acquisition | `src/data_acquisition.py` | OSMnx fetches real street nodes + land-use polygons via spatial join |
| 3 EDA | `src/visualisation.py` | Coordinate map, volume histogram, land-use pie → `01_eda.png` |
| 4 Preprocessing | `src/preprocessing.py` | StandardScaler on lat/lon, volume/access binning, label encoding |
| 5 CLARANS | `src/clarans.py` | From-scratch implementation; finds k medoid hubs → `02_clarans.png`, `03_convergence.png` |
| 6 Decision Tree | `src/decision_tree_profiler.py` | Trains DT on cluster labels; prints IF-THEN rules |
| 7 Evaluation | `src/visualisation.py` | Feature importances, confusion matrix, 5-fold CV → `04_evaluation.png` |
| 8 Export | `main.py` | `deliveries.csv`, `hub_summary.csv` with Google Maps links |

---

## Why These Algorithms?

### CLARANS over K-Means / PAM / CLARA
| Algorithm | Hub = real location? | Scales to city? | Noise robust? |
|---|---|---|---|
| K-Means | ✗ (centroid) | ✓ | ✗ |
| PAM | ✓ | ✗ O(n²k) | ✓ |
| CLARA | ✓ | ✓ (samples) | partial |
| **CLARANS** | **✓** | **✓** | **✓** |

CLARANS performs randomised neighbourhood search on the *full dataset*, finding medoids
(real street locations) efficiently without the O(n²) cost of PAM.

### Decision Tree over SVM / Neural Network
City planners are non-technical. A Decision Tree produces plain IF-THEN rules
that a planner can apply to any new location by hand. Black-box models
(SVM, neural networks) would require an interpretability wrapper and still
wouldn't be as transparent.

---

## Expected Output

Console output ends with:
```
  City                     : Milan, Italy
  Deliveries               : 1,200
  Micro-Hubs identified    : 5

  CLARANS best cost        : 312.xxxx
  Silhouette Coefficient   : 0.4xxx   (threshold 0.30 ✓)

  Decision Tree CV Acc.    : 0.xxx ± 0.xxx
  Decision Tree Test Acc.  : 0.xxx

  Outputs saved to         : outputs/
```

The `hub_summary.csv` includes a `google_maps` column — paste any link
directly into your browser to see the exact hub location on the map.

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ModuleNotFoundError: osmnx` | Run `pip install -r requirements.txt` |
| `InsufficientResponseError` from OSM | OSM server is busy; wait 60 s and retry |
| GDAL / Fiona error on Windows | Use `conda install -c conda-forge osmnx geopandas` |
| Empty land-use categories | Small cities may lack OSM land-use tags; the model still works using "Other" |
| Very slow first run | Normal — OSM downloads are cached after the first run |

---

## References

- Ng, R.T. & Han, J. (2002). *CLARANS: A Method for Clustering Objects for Spatial Data Mining.* IEEE Transactions on Knowledge and Data Engineering.
- Boeing, G. (2017). *OSMnx: New Methods for Acquiring, Constructing, Analyzing, and Visualizing Complex Street Networks.* Computers, Environment and Urban Planning.
- Breiman, L. et al. (1984). *Classification and Regression Trees.* Wadsworth.
