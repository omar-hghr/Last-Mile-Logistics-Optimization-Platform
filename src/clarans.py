"""
src/clarans.py
==============
Phase 5 — CLARANS algorithm implemented from scratch.

CLARANS (Clustering Large Applications based on Randomised Search)
Reference: Ng & Han (2002), "CLARANS: A Method for Clustering Objects
           for Spatial Data Mining", IEEE TKDE.

Why CLARANS and not K-Means / PAM / CLARA?
───────────────────────────────────────────
• K-Means  : centroid = mathematical mean → may fall inside a building.
• PAM      : exact medoid search, O(n²k) — too slow for city-scale data.
• CLARA    : samples sub-sets → may miss the global optimum.
• CLARANS  : random neighbourhood search on the full dataset, scales
             efficiently, and the result is always a real data point
             (a real street location → a real Micro-Hub site).
"""

import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import K_HUBS, CLARANS_LOCAL, CLARANS_MAXNEIGH, RANDOM_SEED


# ── Distance & cost helpers ───────────────────────────────────────────────────

def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.sum((a - b) ** 2)))


def total_cost(data: np.ndarray, medoid_indices: list) -> float:
    """Sum of distances from each point to its nearest medoid."""
    cost = 0.0
    for p in data:
        cost += min(euclidean(p, data[m]) for m in medoid_indices)
    return cost


def assign_clusters(data: np.ndarray, medoid_indices: list) -> np.ndarray:
    """Return cluster label (index into medoid_indices) for every point."""
    labels = []
    for p in data:
        dists = [euclidean(p, data[m]) for m in medoid_indices]
        labels.append(int(np.argmin(dists)))
    return np.array(labels)


# ── CLARANS core ──────────────────────────────────────────────────────────────

def clarans(
    data: np.ndarray,
    num_clusters: int  = K_HUBS,
    num_local: int     = CLARANS_LOCAL,
    max_neighbours: int= CLARANS_MAXNEIGH,
    seed: int          = RANDOM_SEED,
    verbose: bool      = True,
) -> dict:
    """
    Run CLARANS and return a results dictionary.

    Parameters
    ----------
    data          : (n, d) array of scaled coordinates
    num_clusters  : k — number of Micro-Hubs to find
    num_local     : how many independent local searches to run
    max_neighbours: how many failed swap attempts before declaring a local min
    seed          : random seed for reproducibility
    verbose       : print progress

    Returns
    -------
    {
        "medoid_indices" : list of row indices that are medoids,
        "labels"         : (n,) cluster assignment array,
        "best_cost"      : final total cost,
        "cost_history"   : list of cost values across all iterations,
    }
    """
    rng = np.random.default_rng(seed)
    n   = len(data)

    best_medoids  = None
    best_cost     = np.inf
    cost_history  = []

    for local_idx in range(num_local):
        # Random initial medoid set
        current_medoids = list(rng.choice(n, num_clusters, replace=False))
        current_cost    = total_cost(data, current_medoids)
        neighbour_count = 0

        while neighbour_count < max_neighbours:
            # Pick a random medoid to swap out
            swap_out  = int(rng.integers(0, num_clusters))
            # Pick a random non-medoid as the candidate replacement
            non_medoids = [i for i in range(n) if i not in current_medoids]
            candidate   = int(rng.choice(non_medoids))

            new_medoids = current_medoids[:]
            new_medoids[swap_out] = candidate
            new_cost = total_cost(data, new_medoids)

            if new_cost < current_cost:
                # Accept the swap — move to a better neighbourhood
                current_medoids = new_medoids
                current_cost    = new_cost
                neighbour_count = 0          # restart neighbour count
            else:
                neighbour_count += 1         # one more failed attempt

            cost_history.append(current_cost)

        if verbose:
            print(f"  Local search {local_idx + 1}/{num_local}: "
                  f"cost = {current_cost:.4f}  |  medoids = {current_medoids}")

        # Keep the best result across all local searches
        if current_cost < best_cost:
            best_cost    = current_cost
            best_medoids = current_medoids[:]

    labels = assign_clusters(data, best_medoids)

    return {
        "medoid_indices": best_medoids,
        "labels":         labels,
        "best_cost":      best_cost,
        "cost_history":   cost_history,
    }


if __name__ == "__main__":
    # Quick smoke-test with random data
    np.random.seed(0)
    dummy = np.random.randn(200, 2)
    result = clarans(dummy, num_clusters=3, num_local=2, max_neighbours=10)
    print("Medoids:", result["medoid_indices"])
    print("Cost:   ", result["best_cost"])
