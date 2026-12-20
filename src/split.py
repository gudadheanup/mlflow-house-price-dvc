# ---- Step 5: Split the data into training, validation and test sets ----
import pandas as pd
from sklearn.model_selection import train_test_split
 
INPUT = "data/processed/features.csv"
 
if __name__ == "__main__":
    # round_trip reads every number back exactly, so Mac, Windows and Airflow (Linux) make identical files
    df = pd.read_csv(INPUT, float_precision="round_trip")
    # 70% to train, 30% kept aside; random_state=42 gives the same split every time
    train, rest = train_test_split(df, test_size=0.3, random_state=42)
    # The 30% in two halves: 15% validation (choose the model), 15% test (final score)
    validation, test = train_test_split(rest, test_size=0.5, random_state=42)
    train.to_csv("data/processed/train.csv", index=False)
    validation.to_csv("data/processed/validation.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print("Train:", train.shape, " Validation:", validation.shape, " Test:", test.shape)
