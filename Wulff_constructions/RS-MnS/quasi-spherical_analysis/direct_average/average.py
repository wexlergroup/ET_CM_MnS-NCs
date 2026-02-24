import pandas as pd
from pathlib import Path

# -----------------------------------
# Input / Output
# -----------------------------------
csv = "../surface_energy_data.csv"
mu_col = "delta_mu_S"
gamma_col = "surface_energy_J_per_m2"

out = "./gamma_bar_direct_average.csv"

# -----------------------------------
# Read dataset
# -----------------------------------
df = pd.read_csv(csv)

# -----------------------------------
# Compute direct average per delta_mu
# -----------------------------------
summary = (
    df.groupby(mu_col)[gamma_col]
      .agg(
          gamma_avg_direct="mean",
          gamma_min="min",
          gamma_max="max",
          gamma_std="std",
          num_facets="count"
      )
      .reset_index()
      .sort_values(mu_col)
)

# -----------------------------------
# Save results
# -----------------------------------
Path(out).parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(out, index=False)

print("Saved direct average results to:", out)
print(summary.head())
