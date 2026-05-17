"""
src/preprocessing.py
====================
Phase 4 — Feature engineering and scaling for both pipeline stages.

Input  : raw DataFrame from data_acquisition.py
Output : enriched DataFrame + fitted scalers/encoders (returned as dict)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import RANDOM_SEED


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Full preprocessing pipeline.

    Steps
    -----
    1. StandardScaler on lat/lon  →  fair Euclidean distances for CLARANS
    2. Volume binning             →  Low / Medium / High for Decision Tree
    3. Accessibility tiers        →  Restricted / Moderate / High for DT
    4. Label encoding             →  all categoricals → integers for sklearn

    Returns
    -------
    df        : enriched DataFrame with new columns
    artifacts : dict of fitted objects {scaler, le_land, le_vol, le_access}
    """
    df = df.copy()

    # ── 1. Coordinate scaling ─────────────────────────────────────────────────
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[["lat", "lon"]].values)
    df["lat_s"] = scaled[:, 0]
    df["lon_s"] = scaled[:, 1]

    # ── 2. Volume bins ─────────────────────────────────────────────────────────
    df["vol_category"] = pd.cut(
        df["package_volume"],
        bins=[0, 50, 100, 250],
        labels=["Low", "Medium", "High"],
    )

    # ── 3. Accessibility tiers ─────────────────────────────────────────────────
    df["access_tier"] = pd.cut(
        df["road_accessibility"],
        bins=[0, 0.4, 0.7, 1.01],
        labels=["Restricted", "Moderate", "High"],
    )

    # ── 4. Label encoding ─────────────────────────────────────────────────────
    le_land   = LabelEncoder()
    le_vol    = LabelEncoder()
    le_access = LabelEncoder()

    df["land_enc"]   = le_land.fit_transform(df["land_use"])
    df["vol_enc"]    = le_vol.fit_transform(df["vol_category"].astype(str))
    df["access_enc"] = le_access.fit_transform(df["access_tier"].astype(str))

    artifacts = {
        "scaler":    scaler,
        "le_land":   le_land,
        "le_vol":    le_vol,
        "le_access": le_access,
    }

    print("  Preprocessing complete.")
    print(f"  Volume categories:\n{df['vol_category'].value_counts().to_string()}")
    print(f"\n  Access tiers:\n{df['access_tier'].value_counts().to_string()}")

    return df, artifacts
