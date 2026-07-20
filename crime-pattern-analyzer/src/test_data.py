import pandas as pd

df = pd.read_csv("data/raw/crime_data_india/crime_events.csv")
print("✅ Loaded successfully!")
print(df.head())
print("\n✅ Columns:")
print(df.columns)
print("\n✅ Shape (rows, cols):", df.shape)