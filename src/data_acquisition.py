"""
src/data_acquisition.py
=======================
Phase 2 & 2b — Pull real street nodes and land-use polygons from
OpenStreetMap via osmnx, then engineer delivery features.

Returns a ready-to-use pandas DataFrame.
"""

import numpy as np
import pandas as pd
import osmnx as ox
import geopandas as gpd
from shapely.geometry import Point
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (CITY, N_DELIVERIES, RANDOM_SEED, DATA_DIR)


# ── Land-use OSM tag queries ───────────────────────────────────────────────────
LAND_USE_TAGS = {
    "Commercial":  {"landuse": ["commercial", "retail"]},
    "Industrial":  {"landuse": ["industrial"]},
    "Residential": {"landuse": ["residential"]},
    "University":  {"amenity": ["university", "college"]},
}

# ── Realistic feature distributions per land use ──────────────────────────────
LAND_PARAMS = {
    #              access_mean  vol_mean  sample_weight
    "Commercial":  (0.85,       110,      4),
    "Industrial":  (0.92,       85,       3),
    "University":  (0.70,       60,       2),
    "Residential": (0.55,       40,       2),
    "Other":       (0.65,       50,       1),
}


def fetch_street_nodes(city: str = CITY) -> gpd.GeoDataFrame:
    """Download drivable street network and return node GeoDataFrame."""
    print(f"  Fetching drivable street network for '{city}' …")
    print("  (First run downloads from OSM and caches locally — ~30–60 s)")
    G = ox.graph_from_place(city, network_type="drive")
    nodes, _ = ox.graph_to_gdfs(G)
    nodes = (nodes[["y", "x"]]
             .rename(columns={"y": "lat", "x": "lon"})
             .reset_index(drop=True))
    nodes_gdf = gpd.GeoDataFrame(
        nodes,
        geometry=[Point(lon, lat) for lat, lon in zip(nodes.lon, nodes.lat)],
        crs="EPSG:4326",
    )
    print(f"  Street nodes fetched : {len(nodes_gdf):,}")
    return nodes_gdf


def tag_land_use(nodes_gdf: gpd.GeoDataFrame, city: str = CITY) -> gpd.GeoDataFrame:
    """Spatial-join land-use polygons from OSM onto street nodes."""
    nodes_gdf = nodes_gdf.copy()
    nodes_gdf["land_use"] = "Other"

    for label, tags in LAND_USE_TAGS.items():
        try:
            polys = ox.features_from_place(city, tags=tags)
            polys = polys[polys.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
            if polys.empty:
                print(f"  {label:12s}: no polygons found in OSM for this city")
                continue
            polys = polys[["geometry"]]
            polys["_tag"] = label
            joined = gpd.sjoin(nodes_gdf, polys, how="left", predicate="within")
            mask = joined["_tag"] == label
            nodes_gdf.loc[mask[mask].index, "land_use"] = label
            print(f"  {label:12s}: {mask.sum():,} nodes tagged")
        except Exception as exc:
            print(f"  {label:12s}: skipped ({exc})")

    return nodes_gdf


def engineer_features(nodes_gdf: gpd.GeoDataFrame,
                       n: int = N_DELIVERIES,
                       seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Sample n delivery points from real street nodes (weighted by land use),
    add GPS jitter to simulate individual addresses, and generate
    realistic package_volume, road_accessibility, and time_window_hr.
    """
    rng = np.random.default_rng(seed)

    # Weighted sampling: commercial/industrial areas get more deliveries
    weights = np.array([LAND_PARAMS.get(lu, LAND_PARAMS["Other"])[2]
                        for lu in nodes_gdf["land_use"]], dtype=float)
    weights /= weights.sum()

    idx = rng.choice(len(nodes_gdf), size=n, replace=True, p=weights)
    df = nodes_gdf.iloc[idx][["lat", "lon", "land_use"]].copy().reset_index(drop=True)

    # Tiny GPS jitter → simulate actual doorstep addresses
    df["lat"] += rng.normal(0, 0.0001, n)
    df["lon"] += rng.normal(0, 0.0001, n)

    # Road accessibility & package volume from land-use distribution
    access_means = df["land_use"].map(lambda lu: LAND_PARAMS.get(lu, LAND_PARAMS["Other"])[0])
    vol_means    = df["land_use"].map(lambda lu: LAND_PARAMS.get(lu, LAND_PARAMS["Other"])[1])

    df["road_accessibility"] = np.clip(
        access_means + rng.normal(0, 0.06, n), 0.1, 1.0
    )
    df["package_volume"] = np.array([
        int(np.clip(rng.normal(vm, vm * 0.3), 5, 250))
        for vm in vol_means
    ])
    df["time_window_hr"] = rng.choice([4, 8, 12], size=n, p=[0.25, 0.50, 0.25])

    return df


def load_or_fetch(city: str = CITY,
                  n: int = N_DELIVERIES,
                  seed: int = RANDOM_SEED,
                  cache: bool = True) -> pd.DataFrame:
    """
    Main entry point.
    If a cached CSV exists in data/ it is loaded directly (fast).
    Otherwise the full OSM pipeline runs and the result is cached.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_path = os.path.join(DATA_DIR, f"deliveries_{city.replace(' ','_').replace(',','')}.csv")

    if cache and os.path.exists(cache_path):
        print(f"  Loading cached dataset: {cache_path}")
        return pd.read_csv(cache_path)

    print("[DATA ACQUISITION] Running full OSM pipeline …")
    nodes_gdf = fetch_street_nodes(city)
    nodes_gdf = tag_land_use(nodes_gdf, city)
    df = engineer_features(nodes_gdf, n, seed)

    if cache:
        df.to_csv(cache_path, index=False)
        print(f"  Dataset cached → {cache_path}")

    return df


if __name__ == "__main__":
    df = load_or_fetch()
    print(df.head())
    print(df["land_use"].value_counts())
