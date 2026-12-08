import pandas as pd

n_splits=100
# =========================================================
# FILES
# =========================================================

my_file = f"output_data/{n_splits}_splits_BLR_LOO_metrics.csv"


# =========================================================
# READ FILES
# =========================================================

df = pd.read_csv(my_file)

# =========================================================
# AVERAGE METRICS BY SEX, BAND, AND BRAIN REGION
# =========================================================

summary = (
    df.groupby(["band", "ROI"])[
        ["EV", "RMSE", "Rho", "z_mean", "z_std"]
    ]
    .mean()
    .reset_index()
)

# =========================================================
# DISPLAY RESULTS
# =========================================================

print("\nAverage BLR LOO metrics by brain region:")
print(summary.to_string(index=False))

# =========================================================
# SAVE RESULTS
# =========================================================

output_file = f"BLR_LOO_average_metrics_by_region_{n_splits}.csv"
summary.to_csv(output_file, index=False)

print(f"\nSaved to: {output_file}")

