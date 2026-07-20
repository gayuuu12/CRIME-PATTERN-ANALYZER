import pandas as pd

FILE = "data/raw/crime_data_india/crime_events.csv"  # change if needed

df = pd.read_csv(FILE)

print("✅ Loaded:", FILE)
print("Shape:", df.shape)
print("Columns:", list(df.columns))

# Expected columns for your paper pipeline
required_any_date = ["date", "Date", "DATE", "timestamp", "Timestamp", "datetime", "Datetime"]
required_crime_type = ["crime_type", "Crime Type", "CRIME TYPE", "category", "Category", "offense", "Offense"]
required_location = ["location", "Location", "city", "City", "district", "District", "state", "STATE/UT", "STATE"]
required_lat = ["lat", "Lat", "LAT", "latitude", "Latitude"]
required_lon = ["lon", "Lon", "LON", "longitude", "Longitude"]

def has_any(options):
    cols = set(df.columns)
    return any(c in cols for c in options)

print("\n--- Suitability Check ---")
print("Has Date/Timestamp:", has_any(required_any_date))
print("Has Crime Type:", has_any(required_crime_type))
print("Has Location:", has_any(required_location))
print("Has Latitude:", has_any(required_lat))
print("Has Longitude:", has_any(required_lon))

if not has_any(required_any_date) or not has_any(required_crime_type) or not has_any(required_location):
    print("\n❌ This dataset is NOT suitable to implement your paper fully.")
    print("You need an event-level dataset with Date + Crime Type + Location (and Lat/Lon for heatmap).")
else:
    print("\n✅ Dataset is suitable to proceed with paper implementation.")