import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import joblib
import importlib

DATA_PATH = "data/raw/crime_data_india/crime_events.csv"


def make_sequences(series, window=3):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i + window])
        y.append(series[i + window])
    return np.array(X), np.array(y)


def load_tf_modules():
    try:
        tf_models = importlib.import_module("tensorflow.keras.models")
        tf_layers = importlib.import_module("tensorflow.keras.layers")
        Sequential = getattr(tf_models, "Sequential")
        GRU = getattr(tf_layers, "GRU")
        Dense = getattr(tf_layers, "Dense")
        return Sequential, GRU, Dense
    except Exception as e:
        raise RuntimeError(
            "TensorFlow import failed. Install tensorflow in the current environment.\n"
            f"Original error: {e}"
        )


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)

    Sequential, GRU, Dense = load_tf_modules()

    df = pd.read_csv(DATA_PATH)
    df = df[df["STATE/UT"].isin(["TAMIL NADU", "KARNATAKA"])].copy()
    yearly = df.groupby("YEAR")["TOTAL IPC CRIMES"].sum().sort_index()

    values = yearly.values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values).flatten()

    window = 3
    X, y = make_sequences(scaled, window=window)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = Sequential([
        GRU(32, input_shape=(window, 1)),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=200, verbose=0)

    Path("models").mkdir(exist_ok=True)
    model.save("models/gru_total_ipc.h5")
    joblib.dump(
        {"scaler": scaler, "window": window, "years": yearly.index.tolist()},
        "models/gru_meta.pkl"
    )

    print("✅ Saved models/gru_total_ipc.h5")
    print("✅ Saved models/gru_meta.pkl")


if __name__ == "__main__":
    main()