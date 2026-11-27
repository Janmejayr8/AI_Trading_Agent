
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "historical"

files = list(DATA_DIR.glob("*.csv"))

print("Total stock files:", len(files))

# Inspect RELIANCE data
file_path = DATA_DIR / "RELIANCE.csv"

df = pd.read_csv(file_path)

print("\nFirst 5 records:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDate range:")
print("Start:", df.iloc[:, 0].min())
print("End:", df.iloc[:, 0].max())
