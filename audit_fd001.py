import pandas as pd
from pathlib import Path

data = Path(r"C:\Users\Administrator\Documents\MaintainIQ\data\raw\extracted")

columns = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def load(filename):
    return pd.read_csv(
        data / filename,
        sep=r"\s+",
        header=None,
        names=columns
    )

train = load("train_FD001.txt")
test = load("test_FD001.txt")
rul = pd.read_csv(data / "RUL_FD001.txt", header=None, names=["RUL"])

print("=== FD001 STRUCTURAL AUDIT ===")
print("Training shape:", train.shape)
print("Test shape:", test.shape)
print("RUL shape:", rul.shape)

print("\n=== ENGINE COUNTS ===")
print("Training engines:", train["unit"].nunique())
print("Test engines:", test["unit"].nunique())

print("\n=== DATA QUALITY ===")
for name, df in [("Train", train), ("Test", test)]:
    print(f"\n{name}:")
    print("Missing values:", df.isna().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Non-numeric columns:", df.select_dtypes(exclude="number").shape[1])

print("\n=== TRAINING CYCLE SUMMARY ===")
print(train.groupby("unit")["cycle"].agg(
    ["min", "max", "count"]
).describe())

print("\n=== CYCLE CONTINUITY ===")
for name, df in [("Train", train), ("Test", test)]:
    gaps = df.sort_values(["unit", "cycle"]).groupby("unit")["cycle"].diff().dropna()
    print(f"{name} non-consecutive intervals:", (gaps != 1).sum())

print("\n=== TEST RUL CHECK ===")
print("Test engines:", test["unit"].nunique())
print("RUL labels:", len(rul))
print("RUL minimum:", rul["RUL"].min())
print("RUL maximum:", rul["RUL"].max())
print("RUL missing:", rul["RUL"].isna().sum())
