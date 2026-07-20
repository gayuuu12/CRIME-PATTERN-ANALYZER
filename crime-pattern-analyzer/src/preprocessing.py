import pandas as pd
from sklearn.preprocessing import LabelEncoder
from pathlib import Path

RAW_FILE = "data/raw/crime_data_india/crime_events.csv"     # <-- keep event dataset here
OUT_FILE = "data/processed/clean.csv"

# You can change these names to match your dataset columns
COL_DATE = "YEAR"         # or "date"
COL_TIME = "Time"          # or "time" (optional)
COL_LOCATION = "Location"  # or "City"/"District"/"STATE/UT"
COL_TARGET = "Crime Type"  # or "crime_type"

def main():
    df = pd.read_csv(RAW_FILE)
    print("✅ Loaded:", RAW_FILE, "Shape:", df.shape)

    # --- 1) Handle missing values (simple + safe) ---
    df = df.copy()
    df = df.ffill()
    df = df.bfill() # backward fill (extra safety)

    # --- 2) Create datetime ---
    if COL_TIME in df.columns:
        dt = df[COL_DATE].astype(str) + " " + df[COL_TIME].astype(str)
        df["datetime"] = pd.to_datetime(dt, errors="coerce")
    else:
        df["datetime"] = pd.to_datetime(df[COL_DATE], errors="coerce")

    df = df.dropna(subset=["datetime"])  # remove invalid datetime rows

    # --- 3) Time feature extraction ---
    df["day"] = df["datetime"].dt.day
    df["month"] = df["datetime"].dt.month
    df["year"] = df["datetime"].dt.year
    df["hour"] = df["datetime"].dt.hour.fillna(0).astype(int)
    df["weekday"] = df["datetime"].dt.weekday

    # --- 4) Label encoding (Location + Crime Type) ---
    le_loc = LabelEncoder()
    le_target = LabelEncoder()

    df["loc_enc"] = le_loc.fit_transform(df[COL_LOCATION].astype(str))
    df["crime_enc"] = le_target.fit_transform(df[COL_TARGET].astype(str))

    # --- 5) Save processed dataset + encoders ---
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)

    # Save label mappings (very useful in UI)
    loc_map = dict(zip(le_loc.classes_, le_loc.transform(le_loc.classes_)))
    crime_map = dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))

    pd.Series(loc_map).to_csv("data/processed/location_label_map.csv")
    pd.Series(crime_map).to_csv("data/processed/crime_label_map.csv")

    print("✅ Saved:", OUT_FILE)
    print("✅ Saved label maps in data/processed/")

if __name__ == "__main__":
    main()