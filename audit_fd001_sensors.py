import pandas as pd
from pathlib import Path

data = Path(r"C:\Users\Administrator\Documents\MaintainIQ\data\raw\extracted")
columns = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def load(filename):
    return pd.read_csv(data / filename, sep=r"\s+", header=None, names=columns)

train = load("train_FD001.txt")
test = load("test_FD001.txt")
rul = pd.read_csv(data / "RUL_FD001.txt", header=None, names=["RUL"])

sensors = [f"sensor_{i}" for i in range(1, 22)]
settings = ["setting_1", "setting_2", "setting_3"]

print("=== SENSOR VARIABILITY ===")
stats = train[sensors].agg(["min", "max", "mean", "std"]).T
stats["unique_values"] = train[sensors].nunique()
print(stats.to_string())

print("\nConstant sensors:", stats.index[stats["unique_values"] == 1].tolist())
print("Sensors with <= 2 unique values:", stats.index[stats["unique_values"] <= 2].tolist())

print("\n=== OPERATING SETTINGS ===")
print(train[settings].agg(["min", "max", "mean", "std"]).T.to_string())
print("Unique setting combinations:", train[settings].drop_duplicates().shape[0])

print("\n=== ENGINE ID VALIDATION ===")
for name, df in [("Train", train), ("Test", test)]:
    ids = sorted(df["unit"].unique())
    print(name, "IDs exactly 1..100:", ids == list(range(1, 101)))

print("\n=== TEST RUL ALIGNMENT ===")
last_cycles = test.groupby("unit")["cycle"].max().sort_index()
alignment = pd.DataFrame({
    "last_observed_cycle": last_cycles,
    "provided_RUL": rul["RUL"].to_numpy()
})
alignment["implied_failure_cycle"] = (
    alignment["last_observed_cycle"] + alignment["provided_RUL"]
)
print(alignment.head(10).to_string())
print("\nAll implied failure cycles positive:",
      (alignment["implied_failure_cycle"] > 0).all())

print("\n=== AUDIT SUMMARY ===")
print("Sensor count:", len(sensors))
print("Constant sensor count:", int((stats["unique_values"] == 1).sum()))
print("Operating setting columns:", len(settings))
print("Test RUL alignment rows:", len(alignment))
