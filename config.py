# =============================================================================
# config.py  —  Project-wide settings
# Change CITY and K_HUBS here; everything else adapts automatically.
# =============================================================================

# ── Target city (any place name recognised by OpenStreetMap) ─────────────────
CITY = "Milan, Italy"
# Other options:
#   "Rome, Italy"              "Paris, France"
#   "Barcelona, Spain"         "Amsterdam, Netherlands"
#   "Berlin, Germany"          "London, United Kingdom"
#   "Manhattan, New York, USA" "Tokyo, Japan"

# ── Algorithm parameters ─────────────────────────────────────────────────────
K_HUBS          = 5      # number of Micro-Hubs (clusters) to find
N_DELIVERIES    = 1200   # delivery points sampled from real OSM street nodes
CLARANS_LOCAL   = 4      # CLARANS: number of local search restarts
CLARANS_MAXNEIGH= 25     # CLARANS: max neighbours before moving to next local min
RANDOM_SEED     = 42

# ── Decision Tree parameters ─────────────────────────────────────────────────
DT_MAX_DEPTH      = 5
DT_MIN_LEAF       = 15
DT_CRITERION      = "gini"
DT_CV_FOLDS       = 5
DT_TEST_SIZE      = 0.20

# ── Paths ─────────────────────────────────────────────────────────────────────
import os
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")

# ── Plot colours (one per hub) ────────────────────────────────────────────────
HUB_COLORS = [
    "#f97316",   # Hub 0 — orange
    "#4f9cf9",   # Hub 1 — blue
    "#22d3a4",   # Hub 2 — teal
    "#e879f9",   # Hub 3 — violet
    "#facc15",   # Hub 4 — yellow
    "#fb7185",   # Hub 5 (if K > 5)
    "#34d399",   # Hub 6
    "#60a5fa",   # Hub 7
]
