# ---- Step 1: Import the library ----
# csv is built into Python: nothing to install
import csv
 
# ---- Step 2: Say where the data is ----
# DVC tracks this file; Git only tracks data/housing.csv.dvc
DATA_FILE = "data/housing.csv"
 
# ---- Step 3: Read the data ----
# DictReader turns every row into {column name: value}
with open(DATA_FILE, newline="") as f:
    rows = list(csv.DictReader(f))
 
# ---- Step 4: Print a short summary ----
# number of rows (the header line is not counted)
print("Rows:", len(rows))
# average house price over all rows
prices = [float(row["median_house_value"]) for row in rows]
print("Average price:", round(sum(prices) / len(prices)))
