# ---- Step 4: Feature engineering: create new columns the model can use ----
import pandas as pd
 
INPUT = "data/processed/clean.csv"
OUTPUT = "data/processed/features.csv"
TARGET = "median_house_value"
 
# Fixed list, so every dataset gets the same 5 columns
OCEAN_CATEGORIES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
 
 
def add_features(df):
    """Add 3 new columns and turn ocean_proximity into 0/1 columns."""
    df = df.copy()
    # 1. Per-household and per-person values say more than district totals
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["population_per_household"] = df["population"] / df["households"]
    df["income_per_person"] = df["median_income"] * df["households"] / df["population"]
    # 2. One-hot encode the text column with a fixed set of categories
    df["ocean_proximity"] = pd.Categorical(df["ocean_proximity"], categories=OCEAN_CATEGORIES)
    return pd.get_dummies(df, columns=["ocean_proximity"], dtype=float)
 
 
if __name__ == "__main__":
    features = add_features(pd.read_csv(INPUT))
    features.to_csv(OUTPUT, index=False)
    print("Saved", OUTPUT, features.shape)
