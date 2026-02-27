import ast
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

from scipy.spatial import SphericalVoronoi

# -----------------------------
# Inputs
# -----------------------------
csv = "../surface_energy_data/surface_energy_data.csv"
mu_col = "delta_mu_S"
miller_col = "miller_index"
gamma_col = "surface_energy_J_per_m2"

out_summary = "./gamma_bar_spherical_voronoi.csv"
out_weights = "./spherical_voronoi_weights.csv"


# -----------------------------
# Helpers: Miller -> unit normals
# -----------------------------
def parse_miller_index(s: str) -> Tuple[int, int, int]:
    """Parse strings like '(3, -2, 1)' into an integer tuple."""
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


# -----------------------------
# Helpers: vector normalization
# -----------------------------
def _normalize(v: np.ndarray) -> np.ndarray:
    """Normalize vectors row-wise."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1e-15, None)


# -----------------------------
# Spherical Voronoi weights
# -----------------------------
def spherical_voronoi_weights(points_unit: np.ndarray) -> np.ndarray:
    """
    Compute spherical Voronoi cell areas (weights) for unit sphere points.
    Returns:
      w : (m,) normalized weights summing to 1.
    """
    # Ensure points are normalized (unit sphere)
    P = _normalize(points_unit)

    # Build Voronoi on the unit sphere (radius=1, center at origin)
    sv = SphericalVoronoi(P, radius=1.0, center=np.zeros(3))
    sv.sort_vertices_of_regions()

    areas = np.asarray(sv.calculate_areas(), dtype=float)  # sum should be 4*pi

    # Numerical sanity check and normalization
    total = areas.sum()
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("Voronoi areas invalid (sum <= 0). Check point set / SciPy version.")

    # Normalize to sum to 1 for averaging
    w = areas / total
    return w


# -----------------------------
# Main analysis per delta_mu_S
# -----------------------------
def analyze_surface_energy_spherical_voronoi(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each delta_mu_S:
      - Align gamma values with a consistent Miller direction order
      - Use spherical Voronoi cell areas as weights
      - Compute average gamma and RMS anisotropy (piecewise-constant on cells)

    Returns:
      summary_df : per-mu statistics
      weights_df : per-direction Voronoi weights (same for all mu)
    """
    # Use a consistent direction order across all mu
    miller_order = tuple(df[miller_col].drop_duplicates().tolist())
    miller_int = np.array([parse_miller_index(s) for s in miller_order], dtype=int)
    n_miller = unit_normals_from_miller(miller_int)  # (m,3)

    # Voronoi weights for directions
    w = spherical_voronoi_weights(n_miller)  # sum=1

    weights_df = pd.DataFrame({
        miller_col: miller_order,
        "voronoi_weight": w
    })

    rows = []
    for mu, g in df.groupby(mu_col, sort=True):
        # Align gamma to miller_order
        g_aligned = g.set_index(miller_col).reindex(miller_order)
        if g_aligned[gamma_col].isna().any():
            missing = g_aligned[g_aligned[gamma_col].isna()].index.tolist()[:10]
            raise ValueError(f"mu={mu}: missing gamma for some Miller directions, e.g. {missing}")

        gamma = g_aligned[gamma_col].to_numpy(float)

        # Spherical average and RMS using Voronoi weights
        gamma_avg = float(np.sum(w * gamma))
        gamma2_avg = float(np.sum(w * (gamma**2)))
        gamma_rms = float(np.sqrt(max(gamma2_avg - gamma_avg**2, 0.0)))

        # Discrete min/max on the provided directions
        imin = int(np.argmin(gamma))
        imax = int(np.argmax(gamma))

        rows.append({
            mu_col: float(mu),
            "gamma_avg_voronoi": gamma_avg,
            "gamma_rms_voronoi": gamma_rms,
            "anisotropy_rms_over_mean": gamma_rms / gamma_avg if gamma_avg != 0 else np.nan,
            "gamma_min_discrete": float(gamma[imin]),
            "gamma_min_miller": miller_order[imin],
            "gamma_max_discrete": float(gamma[imax]),
            "gamma_max_miller": miller_order[imax],
        })

    summary_df = pd.DataFrame(rows).sort_values(mu_col).reset_index(drop=True)
    return summary_df, weights_df


def main():
    df = pd.read_csv(csv)

    summary_df, weights_df = analyze_surface_energy_spherical_voronoi(df)

    Path(out_summary).parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_summary, index=False)
    weights_df.to_csv(out_weights, index=False)

    print("Wrote:", out_summary)
    print("Wrote:", out_weights)
    print(summary_df.head())


if __name__ == "__main__":
    main()
