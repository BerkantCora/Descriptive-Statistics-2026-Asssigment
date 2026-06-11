"""Download the sleep75 dataset from Boston College archive."""
import urllib.request
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

url = "http://fmwww.bc.edu/ec-p/data/wooldridge/sleep75.dta"
dta_path = os.path.join(DATA_DIR, "sleep75.dta")

print(f"Downloading sleep75.dta from {url}...")
urllib.request.urlretrieve(url, dta_path)
print(f"Saved to {dta_path}")

# Convert to CSV
import pandas as pd
df = pd.read_stata(dta_path)
csv_path = os.path.join(DATA_DIR, "sleep75.csv")
df.to_csv(csv_path, index=False)
print(f"Converted to CSV: {csv_path}")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(df.head())
