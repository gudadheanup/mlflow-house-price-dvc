# ---- Step 3: Preprocessing: clean the raw data ----
import os
 
import pandas as pd
 
INPUT = "data/housing.csv"
OUTPUT = "data/processed/clean.csv"
 
 
def preprocess(df):
    """Remove duplicate rows. Missing values are filled later, by the model pipeline."""
    df = df.copy()
    # Remove rows that appear twice
    df = df.drop_duplicates()
    # total_bedrooms keeps its 207 missing values: the median that fills them must be
    # learned from the training data only, so train.py fills them (no data leakage)
    return df
 
 
if __name__ == "__main__":
    raw = pd.read_csv(INPUT)
    clean = preprocess(raw)
    # Create data/processed/ the first time
    os.makedirs("data/processed", exist_ok=True)
    clean.to_csv(OUTPUT, index=False)
    print("Duplicate rows removed:", len(raw) - len(clean))
    missing = clean["total_bedrooms"].isna().sum()
    print("Missing total_bedrooms (filled in train.py):", missing)
    print("Saved", OUTPUT, clean.shape)
