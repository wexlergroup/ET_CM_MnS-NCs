import ast
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Dict, List, Optional

# -----------------------------
# Inputs
# -----------------------------
csv = "../surface_energy_data/surface_energy_data.csv"
mu_col = "delta_mu_S"
miller_col = "miller_index"
gamma_col = "surface_energy_J_per_m2"

out_summary = "./gamma_bar_cubic_expansion.csv"
out_coeffs  = "./cubic_expansion_coeffs.csv"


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
# Cubic expansion basis
# -----------------------------
@dataclass(frozen=True)
class CubicBasisSpec:
    """Definition of cubic-invariant basis and their exact spherical averages."""
    names: Tuple[str, ...]
    avg_on_sphere: np.ndarray  # <B_i> over the unit sphere, shape (p,)

def cubic_basis_matrix(nxyz: np.ndarray, include: Optional[List[str]] = None) -> Tuple[np.ndarray, CubicBasisSpec]:
    """
    Build a cubic-symmetric polynomial basis matrix A for directions n=(x,y,z).

    Basis functions used (cubic invariants):
      B0  = 1
      B4  = x^4 + y^4 + z^4
      B6  = x^6 + y^6 + z^6
      B8a = x^8 + y^8 + z^8
      B8b = x^4 y^4 + y^4 z^4 + z^4 x^4
      B10 = x^10 + y^10 + z^10

    You can select a subset via `include`.
    """
    x, y, z = nxyz[:, 0], nxyz[:, 1], nxyz[:, 2]

    # Define candidate basis columns
    cols: Dict[str, np.ndarray] = {
        "B0":  np.ones_like(x),
        "B4":  x**4 + y**4 + z**4,
        "B6":  x**6 + y**6 + z**6,
        "B8a": x**8 + y**8 + z**8,
        "B8b": (x**4)*(y**4) + (y**4)*(z**4) + (z**4)*(x**4),
        "B10": x**10 + y**10 + z**10,
    }

    # Exact spherical averages of each basis on the unit sphere
    # For uniform direction on S^2: <x^(2k)> = 1/(2k+1)
    # and <x^4 y^4> = 1/105 (a standard isotropic moment)
    avgs: Dict[str, float] = {
        "B0":  1.0,
        "B4":  3.0/5.0,
        "B6":  3.0/7.0,
        "B8a": 3.0/9.0,
        "B8b": 1.0/35.0,   # = 3*(1/105)
        "B10": 3.0/11.0,
    }

    names = list(cols.keys()) if include is None else include
    for n in names:
        if n not in cols:
            raise ValueError(f"Unknown basis name {n!r}. Allowed: {list(cols.keys())}")

    A = np.column_stack([cols[n] for n in names]).astype(float)
    avg_vec = np.array([avgs[n] for n in names], dtype=float)

    spec = CubicBasisSpec(names=tuple(names), avg_on_sphere=avg_vec)
    return A, spec


# -----------------------------
# Fit + analysis
# -----------------------------
def fit_cubic_expansion(nxyz: np.ndarray, gamma: np.ndarray, basis_include: Optional[List[str]] = None) -> Tuple[np.ndarray, CubicBasisSpec]:
    """
    Least-squares fit gamma(n) ≈ A(n) @ c using cubic-invariant basis.
    Returns coefficients c and basis specification.
    """
    A, spec = cubic_basis_matrix(nxyz, include=basis_include)
    c, *_ = np.linalg.lstsq(A, gamma, rcond=None)
    return c, spec

def sphere_sample_uniform(num: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random points on unit sphere S^2."""
    u = rng.random(num)
    v = rng.random(num)
    theta = np.arccos(1 - 2*u)      # polar angle
    phi = 2*np.pi*v                 # azimuth
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return np.column_stack([x, y, z])

def evaluate_cubic_model(nxyz: np.ndarray, c: np.ndarray, spec: CubicBasisSpec) -> np.ndarray:
    """Evaluate fitted cubic model at directions nxyz."""
    A, _ = cubic_basis_matrix(nxyz, include=list(spec.names))
    return A @ c

def analyze_per_mu(
    df: pd.DataFrame,
    basis_include: Optional[List[str]] = None,
    mc_points: int = 200_000,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each delta_mu_S:
      1) Fit cubic expansion coefficients c
      2) Compute exact spherical average from <B_i>
      3) Compute anisotropy RMS by Monte Carlo on sphere (no Lebedev)
      4) Report min/max among the provided discrete Miller directions

    Returns:
      summary_df: per-mu statistics
      coeffs_df:  per-mu fitted coefficients (one row per mu)
    """
    # Build consistent direction list (unique Miller indices)
    miller_order = tuple(df[miller_col].drop_duplicates().tolist())
    miller_int = np.array([parse_miller_index(s) for s in miller_order], dtype=int)
    n_miller = unit_normals_from_miller(miller_int)

    rng = np.random.default_rng(seed)
    n_mc = sphere_sample_uniform(mc_points, rng)

    summary_rows = []
    coeffs_rows = []

    for mu, g in df.groupby(mu_col, sort=True):
        # Align gamma values with miller_order
        g_aligned = g.set_index(miller_col).reindex(miller_order)
        if g_aligned[gamma_col].isna().any():
            missing = g_aligned[g_aligned[gamma_col].isna()].index.tolist()[:10]
            raise ValueError(f"mu={mu}: missing gamma for some Miller directions, e.g. {missing}")

        gamma_vec = g_aligned[gamma_col].to_numpy(float)

        # Fit cubic expansion
        c, spec = fit_cubic_expansion(n_miller, gamma_vec, basis_include=basis_include)

        # Exact spherical average using known <B_i> over S^2
        gamma_avg_exact = float(np.dot(c, spec.avg_on_sphere))

        # Monte Carlo estimate of RMS anisotropy on S^2
        gamma_mc = evaluate_cubic_model(n_mc, c, spec)
        gamma_mc_mean = float(gamma_mc.mean())
        gamma_rms = float(np.sqrt(np.mean((gamma_mc - gamma_mc_mean)**2)))

        # Discrete min/max among provided directions
        imin = int(np.argmin(gamma_vec))
        imax = int(np.argmax(gamma_vec))

        summary_rows.append({
            mu_col: float(mu),
            "gamma_avg_exact": gamma_avg_exact,
            "gamma_avg_mc_check": gamma_mc_mean,
            "gamma_rms_mc": gamma_rms,
            "anisotropy_rms_over_mean": gamma_rms / gamma_avg_exact if gamma_avg_exact != 0 else np.nan,
            "gamma_min_discrete": float(gamma_vec[imin]),
            "gamma_min_miller": miller_order[imin],
            "gamma_max_discrete": float(gamma_vec[imax]),
            "gamma_max_miller": miller_order[imax],
            "basis": ",".join(spec.names),
        })

        row = {mu_col: float(mu)}
        for name, val in zip(spec.names, c):
            row[f"coef_{name}"] = float(val)
        coeffs_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(mu_col).reset_index(drop=True)
    coeffs_df = pd.DataFrame(coeffs_rows).sort_values(mu_col).reset_index(drop=True)
    return summary_df, coeffs_df


def main():
    df = pd.read_csv(csv)

    # Choose which cubic basis terms you want to include.
    # If you want a "cubic expansion" up to degree 10, keep all defaults (None).
    # You can also restrict, e.g. include=["B0","B4","B6","B8a","B8b"].
    basis_include = None

    summary_df, coeffs_df = analyze_per_mu(
        df,
        basis_include=basis_include,
        mc_points=200_000,  # increase for more accurate RMS (costs time)
        seed=0
    )

    Path(out_summary).parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_summary, index=False)
    coeffs_df.to_csv(out_coeffs, index=False)

    print("Wrote:", out_summary)
    print("Wrote:", out_coeffs)
    print(summary_df.head())


if __name__ == "__main__":
    main()
