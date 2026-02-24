import ast
from dataclasses import dataclass
from typing import Tuple
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import lebedev_rule


csv = "../surface_energy_data/surface_energy_data.csv"
mu_col = "delta_mu_S"
miller_col = "miller_index"
gamma_col = "surface_energy_J_per_m2"
out = "./gamma_bar_lebedev.csv"


def parse_miller_index(s: str) -> Tuple[int, int, int]:
    """Parse strings like '(3, -2, 1)' to an integer tuple."""
    t = ast.literal_eval(s)
    if not (isinstance(t, (tuple, list)) and len(t) == 3):
        raise ValueError(f"Could not parse miller_index={s!r} as a length-3 tuple/list.")
    return int(t[0]), int(t[1]), int(t[2])

def unit_normals_from_miller(miller: np.ndarray) -> np.ndarray:
    """Convert (h,k,l) rows to unit vectors."""
    norms = np.linalg.norm(miller.astype(float), axis=1)
    if np.any(norms == 0):
        raise ValueError("Found a (0,0,0) Miller index, which is invalid.")
    return miller / norms[:, None]


@dataclass(frozen=True)
class LebedevWeights:
    miller_index_order: Tuple[str, ...]
    areas: np.ndarray  # shape (m,)

def get_lebedev_nodes_weights(order=29):
    try:
        (x, y, z), w = lebedev_rule(order)
        U = np.column_stack([x, y, z])
        w = np.asarray(w, float)
        # Normalize weights to sum to 1
        w = w / w.sum()
        return U, w
    except Exception:
        return None, None
    
def map_lebedev_weights_to_miller(
    miller_unit: np.ndarray,
    lebedev_U: np.ndarray,
    lebedev_w: np.ndarray,
) -> np.ndarray:
    """
    Map Lebedev quadrature weights onto the discrete Miller direction set.

    Each Lebedev node is assigned to the nearest Miller direction
    (maximum dot product). The Lebedev weight is accumulated
    onto that Miller direction.

    Returns:
        w_miller : (m,) array of effective weights for each Miller direction
                   (normalized to sum to 1)
    """
    # Compute dot products between Lebedev nodes and Miller directions
    dots = lebedev_U @ miller_unit.T  # shape (n_nodes, n_miller)

    # Find nearest Miller direction for each Lebedev node
    nearest_idx = np.argmax(dots, axis=1)

    # Accumulate weights
    w_miller = np.zeros(miller_unit.shape[0], dtype=float)
    np.add.at(w_miller, nearest_idx, lebedev_w)

    # Ensure normalization
    total = w_miller.sum()
    if total <= 0:
        raise ValueError("Mapped weights sum to zero. Check inputs.")

    return w_miller / total


def build_miller_basis(df: pd.DataFrame):
    """
    Extract unique Miller indices from the dataframe
    and compute corresponding unit normals.

    Returns:
        miller_order : tuple of Miller index strings
        miller_unit  : (m,3) array of unit normal vectors
    """
    miller_order = tuple(df[miller_col].drop_duplicates().tolist())
    miller_int = np.array(
        [parse_miller_index(s) for s in miller_order],
        dtype=int
    )
    miller_unit = unit_normals_from_miller(miller_int)
    return miller_order, miller_unit

def compute_avg_surface_energy_for_each_mu(
    df: pd.DataFrame,
    lebedev_order: int = 29,
):
    """
    For each delta_mu_S:
        - Align gamma values with Miller direction order
        - Apply mapped Lebedev weights
        - Compute weighted average surface energy

    Returns:
        summary_df  : DataFrame containing average surface energy per mu
        leb_weights : LebedevWeights object
    """

    # Build global Miller direction basis
    miller_order, miller_unit = build_miller_basis(df)

    # Generate Lebedev quadrature
    U, w = get_lebedev_nodes_weights(order=lebedev_order)
    if U is None or w is None:
        raise RuntimeError(f"lebedev_rule(order={lebedev_order}) failed.")

    # Map Lebedev weights onto Miller directions
    w_miller = map_lebedev_weights_to_miller(miller_unit, U, w)
    leb_weights = LebedevWeights(
        miller_index_order=miller_order,
        areas=w_miller
    )

    rows = []

    # Loop over chemical potentials
    for mu, g in df.groupby(mu_col, sort=True):

        # Align gamma values with Miller order
        g_aligned = g.set_index(miller_col).reindex(miller_order)

        if g_aligned[gamma_col].isna().any():
            raise ValueError(
                f"Missing surface energy values for mu={mu} in some Miller directions."
            )

        gamma_vec = g_aligned[gamma_col].to_numpy(float)

        # Weighted spherical average
        gamma_avg = float(np.sum(w_miller * gamma_vec))

        # Additional statistics
        gamma_min = float(gamma_vec.min())
        gamma_max = float(gamma_vec.max())
        imin = int(np.argmin(gamma_vec))
        imax = int(np.argmax(gamma_vec))

        rows.append({
            mu_col: mu,
            "gamma_avg": gamma_avg,
            "gamma_min": gamma_min,
            "gamma_min_miller": miller_order[imin],
            "gamma_max": gamma_max,
            "gamma_max_miller": miller_order[imax],
        })

    summary_df = (
        pd.DataFrame(rows)
        .sort_values(mu_col)
        .reset_index(drop=True)
    )

    return summary_df, leb_weights


df = pd.read_csv(csv)

summary, leb_w = compute_avg_surface_energy_for_each_mu(
    df,
    lebedev_order=29
)

Path(out).parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(out, index=False)

print("Saved average surface energy to:", out)
print(summary.head())