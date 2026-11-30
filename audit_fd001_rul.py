import pandas as pd
from pathlib import Path

data = Path(r"C:\Users\Administrator\Documents\MaintainIQ\data\raw\extracted")

columns = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

train = pd.read_csv(
    data / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

train["failure_cycle"] = train.groupby("unit")["cycle"].transform("max")
train["RUL"] = train["failure_cycle"] - train["cycle"]

print("=== TRAINING RUL VALIDATION ===")
print("Total rows:", len(train))
print("Engine count:", train["unit"].nunique())
print("Minimum RUL:", train["RUL"].min())
print("Maximum RUL:", train["RUL"].max())
print("Zero-RUL rows:", (train["RUL"] == 0).sum())
print("Negative RUL rows:", (train["RUL"] < 0).sum())

print("\n=== FINAL CYCLE VALIDATION ===")
final_rows = train.loc[train.groupby("unit")["cycle"].idxmax()]
print("Final rows:", len(final_rows))
print("All final RUL values zero:", (final_rows["RUL"] == 0).all())

print("\n=== RUL DISTRIBUTION ===")
print(train["RUL"].describe())

print("\n=== SAMPLE ENGINE ===")
print(
    train[train["unit"] == 1][["unit", "cycle", "failure_cycle", "RUL"]]
    .head(5).to_string(index=False)
)
print("...")
print(
    train[train["unit"] == 1][["unit", "cycle", "failure_cycle", "RUL"]]
    .tail(5).to_string(index=False)
)
