import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

try:
    from catboost import CatBoostRegressor, CatBoostClassifier
except Exception:
    CatBoostRegressor = None
    CatBoostClassifier = None

try:
    from prophet import Prophet
except Exception:
    Prophet = None


DATA_PATH = "data/raw/crime_data_india/crime_events.csv"

FOCUS_STATES = ["Tamil Nadu", "Karnataka"]

CITY_COORDS = {
    "Tamil Nadu": {"city": "Chennai", "lat": 13.0827, "lon": 80.2707},
    "Karnataka": {"city": "Bangalore", "lat": 12.9716, "lon": 77.5946}
}


def load_raw():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def normalize_state_name(state):
    if state is None:
        return None
    return str(state).strip().title()


def is_allowed_state(state: str) -> bool:
    return normalize_state_name(state) in FOCUS_STATES


def dataset_status():
    status = {
        "type": "info",
        "message": "",
        "path": DATA_PATH,
        "exists": os.path.exists(DATA_PATH)
    }

    if not status["exists"]:
        status["type"] = "error"
        status["message"] = f"Dataset not found at: {DATA_PATH}"
        status["shape"] = None
        status["columns"] = []
        status["states_count"] = 0
        status["years_min"] = None
        status["years_max"] = None
        return status

    try:
        df = load_raw()
        df["STATE/UT"] = df["STATE/UT"].astype(str).str.strip().str.title()
        filtered = df[df["STATE/UT"].isin(FOCUS_STATES)].copy()

        status["shape"] = filtered.shape
        status["columns"] = list(filtered.columns)
        status["states_count"] = filtered["STATE/UT"].nunique() if "STATE/UT" in filtered.columns else 0
        status["years_min"] = int(filtered["YEAR"].min()) if not filtered.empty else None
        status["years_max"] = int(filtered["YEAR"].max()) if not filtered.empty else None

        total_rows = filtered.shape[0]
        total_cols = filtered.shape[1]

        status["type"] = "success"
        status["message"] = (
            f"Dataset loaded successfully | Rows: {total_rows} | "
            f"Columns: {total_cols} | States: {status['states_count']} | "
            f"Years: {status['years_min']} to {status['years_max']}"
        )
        return status

    except Exception as e:
        status["type"] = "error"
        status["message"] = f"Error loading dataset: {str(e)}"
        status["shape"] = None
        status["columns"] = []
        status["states_count"] = 0
        status["years_min"] = None
        status["years_max"] = None
        return status


def list_states(df=None):
    return FOCUS_STATES


def filter_states(df, states=None):
    df = df.copy()
    df["STATE/UT"] = df["STATE/UT"].astype(str).str.strip().str.title()

    if not states:
        states = FOCUS_STATES
    else:
        states = [normalize_state_name(s) for s in states]

    return df[df["STATE/UT"].isin(states)].copy()


def build_long_format(df):
    id_vars = ["STATE/UT", "YEAR"]
    value_vars = [c for c in df.columns if c not in id_vars]
    return df.melt(
        id_vars=id_vars,
        value_vars=value_vars,
        var_name="Crime_Type",
        value_name="Crime_Count"
    )


def save_processed_outputs(df, long_df):
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/processed/filtered_states.csv", index=False)
    long_df.to_csv("data/processed/crime_long.csv", index=False)


def prepare_features(df):
    if "TOTAL IPC CRIMES" not in df.columns:
        raise ValueError("Column 'TOTAL IPC CRIMES' not found in dataset")
    X = df[["STATE/UT", "YEAR"]].copy()
    y = df["TOTAL IPC CRIMES"].copy()
    return X, y


def train_catboost_regression(states=None):
    if CatBoostRegressor is None:
        raise RuntimeError("CatBoost is not installed properly.")

    if states:
        normalized_states = [normalize_state_name(s) for s in states]
        invalid = [s for s in normalized_states if s not in FOCUS_STATES]
        if invalid:
            return {
                "error": "Not available for current project scope. Please select only Tamil Nadu and Karnataka."
            }

    df = load_raw()
    df = filter_states(df, states)

    X, y = prepare_features(df)

    model = CatBoostRegressor(
        iterations=500,
        depth=8,
        learning_rate=0.08,
        loss_function="RMSE",
        verbose=100
    )

    cat_features = [0]
    model.fit(X, y, cat_features=cat_features)

    pred = model.predict(X)
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    mae = float(mean_absolute_error(y, pred))
    r2 = float(r2_score(y, pred))

    Path("models").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    joblib.dump(model, "models/catboost_total_ipc.pkl")

    pd.DataFrame([{
        "Model": "CatBoostRegressor",
        "Target": "TOTAL IPC CRIMES",
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "RowsUsed": len(df)
    }]).to_csv("outputs/results_summary.csv", index=False)

    return {
        "model_path": "models/catboost_total_ipc.pkl",
        "rows_used": len(df),
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "r2": round(r2, 3)
    }


def load_catboost_model():
    path = "models/catboost_total_ipc.pkl"
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def predict_total_ipc(state, year):
    state = normalize_state_name(state)

    if not is_allowed_state(state):
        return {"error": "Not available for current project scope. Please select only Tamil Nadu or Karnataka."}

    model = load_catboost_model()
    if model is None:
        return {"error": "Model not trained. Please train CatBoost first."}

    X = pd.DataFrame([{"STATE/UT": state, "YEAR": int(year)}])
    pred = float(model.predict(X)[0])

    return {
        "state": state,
        "year": int(year),
        "predicted_total_ipc": round(pred, 2)
    }


def prophet_forecast_total_ipc(periods=18):
    if Prophet is None:
        raise RuntimeError("Prophet is not installed properly.")

    df = load_raw()
    df = filter_states(df, FOCUS_STATES)

    yearly = df.groupby("YEAR")["TOTAL IPC CRIMES"].sum().reset_index()

    if yearly.empty:
        return {"error": "No data available for combined forecasting."}

    yearly["ds"] = pd.to_datetime(yearly["YEAR"].astype(str) + "-01-01")
    yearly["y"] = yearly["TOTAL IPC CRIMES"]

    data = yearly[["ds", "y"]].copy()

    model = Prophet()
    model.fit(data)

    future = model.make_future_dataframe(periods=periods, freq="YE")
    forecast = model.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    Path("outputs").mkdir(exist_ok=True)

    csv_path = "outputs/forecast_total_ipc.csv"
    graph_path = "outputs/prophet_forecast.png"

    forecast.to_csv(csv_path, index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(data["ds"], data["y"], marker="o", label="Historical Data")
    plt.plot(forecast["ds"], forecast["yhat"], marker="o", label="Forecast")
    plt.fill_between(
        forecast["ds"],
        forecast["yhat_lower"],
        forecast["yhat_upper"],
        alpha=0.2
    )
    plt.title("Prophet Forecast of Total IPC Crimes - Combined")
    plt.xlabel("Year")
    plt.ylabel("Total IPC Crimes")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(graph_path)
    plt.close()

    preview = forecast.tail(10).to_string(index=False)

    return {
        "state": "Combined (Tamil Nadu + Karnataka)",
        "csv_path": csv_path,
        "graph_path": graph_path,
        "preview": preview
    }


def prophet_forecast_state_total_ipc(state, periods=18):
    if Prophet is None:
        raise RuntimeError("Prophet is not installed properly.")

    state = normalize_state_name(state)

    if not is_allowed_state(state):
        return {"error": "Only Tamil Nadu and Karnataka allowed."}

    df = load_raw()
    df = filter_states(df, [state])

    yearly = df.groupby("YEAR")["TOTAL IPC CRIMES"].sum().reset_index()

    if yearly.empty:
        return {"error": f"No data available for {state}."}

    yearly["ds"] = pd.to_datetime(yearly["YEAR"].astype(str) + "-01-01")
    yearly["y"] = yearly["TOTAL IPC CRIMES"]

    data = yearly[["ds", "y"]].copy()

    model = Prophet()
    model.fit(data)

    future = model.make_future_dataframe(periods=periods, freq="YE")
    forecast = model.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    Path("outputs").mkdir(exist_ok=True)

    safe_state = state.lower().replace(" ", "_")
    csv_path = f"outputs/forecast_total_ipc_{safe_state}.csv"
    graph_path = f"outputs/prophet_forecast_{safe_state}.png"

    forecast.to_csv(csv_path, index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(data["ds"], data["y"], marker="o", label=f"{state} Historical Data")
    plt.plot(forecast["ds"], forecast["yhat"], marker="o", label=f"{state} Forecast")
    plt.fill_between(
        forecast["ds"],
        forecast["yhat_lower"],
        forecast["yhat_upper"],
        alpha=0.2
    )
    plt.title(f"Prophet Forecast of Total IPC Crimes - {state}")
    plt.xlabel("Year")
    plt.ylabel("Total IPC Crimes")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(graph_path)
    plt.close()

    forecast_only = forecast[forecast["ds"].dt.year > 2012]
    preview = forecast_only.to_string(index=False)

    return {
        "state": state,
        "csv_path": csv_path,
        "graph_path": graph_path,
        "preview": preview
    }


def get_crime_columns(df):
    ignore = {"STATE/UT", "YEAR", "TOTAL IPC CRIMES"}
    return [c for c in df.columns if c not in ignore]


def crime_type_summary(df, state):
    state = normalize_state_name(state)

    if not is_allowed_state(state):
        raise ValueError("Not available for current project scope. Please select only Tamil Nadu or Karnataka.")

    df = df.copy()
    df["STATE/UT"] = df["STATE/UT"].astype(str).str.strip().str.title()

    sdf = df[df["STATE/UT"] == state].copy()
    crime_cols = get_crime_columns(sdf)

    totals = sdf[crime_cols].sum().sort_values(ascending=False)
    top5 = totals.head(5)

    trend = sdf[["YEAR"] + top5.index.tolist()].sort_values("YEAR")

    return {
        "state": state,
        "top5": top5.to_dict(),
        "trend_rows": trend.to_dict(orient="records"),
        "trend_cols": ["YEAR"] + top5.index.tolist()
    }


def compare_two_states_top_crimes(df, state1, state2):
    state1 = normalize_state_name(state1)
    state2 = normalize_state_name(state2)

    if not is_allowed_state(state1) or not is_allowed_state(state2):
        return {
            "error": "Not available for current project scope. Please compare only Tamil Nadu and Karnataka."
        }

    return {
        "A": crime_type_summary(df, state1),
        "B": crime_type_summary(df, state2)
    }


def gru_forecast_next_years(n_years=18):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import MinMaxScaler

    try:
        import importlib
        tf_models = importlib.import_module("tensorflow.keras.models")
        load_model = getattr(tf_models, "load_model")

        if os.path.exists("models/gru_total_ipc.h5") and os.path.exists("models/gru_meta.pkl"):
            meta = joblib.load("models/gru_meta.pkl")
            scaler = meta["scaler"]
            window = meta["window"]

            df = load_raw()
            df = filter_states(df, FOCUS_STATES)
            yearly = df.groupby("YEAR")["TOTAL IPC CRIMES"].sum().sort_index()

            vals = yearly.values.reshape(-1, 1)
            scaled = scaler.transform(vals).flatten()

            model = load_model("models/gru_total_ipc.h5")

            history = scaled.tolist()
            preds_scaled = []

            for _ in range(n_years):
                x_in = np.array(history[-window:]).reshape(1, window, 1)
                p = float(model.predict(x_in, verbose=0)[0][0])
                preds_scaled.append(p)
                history.append(p)

            preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten().tolist()
            last_year = int(yearly.index.max())
            future_years = [last_year + i for i in range(1, n_years + 1)]

            out = [{"YEAR": y, "GRU_PRED_TOTAL_IPC": round(v, 2)} for y, v in zip(future_years, preds)]

            Path("outputs").mkdir(exist_ok=True)
            csv_path = "outputs/gru_forecast_total_ipc.csv"
            pd.DataFrame(out).to_csv(csv_path, index=False)

            return {
                "csv_path": csv_path,
                "rows": out,
                "model_used": "GRU"
            }
    except Exception:
        pass

    try:
        df = load_raw()
        df = filter_states(df, FOCUS_STATES)
        yearly = df.groupby("YEAR")["TOTAL IPC CRIMES"].sum().sort_index()

        values = yearly.values.astype(float).reshape(-1, 1)

        scaler = MinMaxScaler()
        scaled_values = scaler.fit_transform(values).flatten()

        window = 3
        X, y = [], []

        for i in range(window, len(scaled_values)):
            X.append(scaled_values[i-window:i])
            y.append(scaled_values[i])

        X = np.array(X)
        y = np.array(y)

        model = MLPRegressor(
            hidden_layer_sizes=(50, 30),
            activation="relu",
            solver="adam",
            max_iter=2000,
            random_state=42
        )
        model.fit(X, y)

        history = scaled_values.tolist()
        preds_scaled = []

        for _ in range(n_years):
            x_in = np.array(history[-window:]).reshape(1, -1)
            pred = float(model.predict(x_in)[0])
            preds_scaled.append(pred)
            history.append(pred)

        preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten().tolist()
        last_year = int(yearly.index.max())
        future_years = [last_year + i for i in range(1, n_years + 1)]

        out = [{"YEAR": y, "GRU_PRED_TOTAL_IPC": round(v, 2)} for y, v in zip(future_years, preds)]

        Path("outputs").mkdir(exist_ok=True)
        csv_path = "outputs/gru_forecast_total_ipc.csv"
        pd.DataFrame(out).to_csv(csv_path, index=False)

        return {
            "csv_path": csv_path,
            "rows": out,
            "model_used": "Fallback Sequence Model"
        }

    except Exception as e:
        return {"error": f"GRU fallback forecasting failed: {str(e)}"}


def build_folium_map(year):
    try:
        import folium
    except Exception:
        return {"error": "Folium library not installed"}

    year = int(year)

    if year <= 2012:
        df = load_raw()
        df = filter_states(df, FOCUS_STATES)
        df = df[df["YEAR"] == year]

        if df.empty:
            return {"error": "No historical data available for selected year."}

        m = folium.Map(location=[13.5, 79.5], zoom_start=6)

        for _, row in df.iterrows():
            state = row["STATE/UT"]
            total = row["TOTAL IPC CRIMES"]

            if state in CITY_COORDS:
                lat = CITY_COORDS[state]["lat"]
                lon = CITY_COORDS[state]["lon"]
                city = CITY_COORDS[state]["city"]
                radius = max(5, float(total) / 50000)

                folium.CircleMarker(
                    location=[lat, lon],
                    radius=radius,
                    color="red",
                    fill=True,
                    fill_color="red",
                    fill_opacity=0.6,
                    popup=f"""
                    <b>{city} ({state})</b><br>
                    Year: {year}<br>
                    Total IPC Crimes: {int(total)}<br>
                    Data Type: Historical
                    """,
                    tooltip=city
                ).add_to(m)

    else:
        model = load_catboost_model()
        if model is None:
            return {"error": "Model not trained. Please train CatBoost first."}

        m = folium.Map(location=[13.5, 79.5], zoom_start=6)

        for state in FOCUS_STATES:
            if state in CITY_COORDS:
                X = pd.DataFrame([{"STATE/UT": state, "YEAR": year}])
                pred = float(model.predict(X)[0])

                lat = CITY_COORDS[state]["lat"]
                lon = CITY_COORDS[state]["lon"]
                city = CITY_COORDS[state]["city"]
                radius = max(5, float(pred) / 50000)

                folium.CircleMarker(
                    location=[lat, lon],
                    radius=radius,
                    color="red",
                    fill=True,
                    fill_color="red",
                    fill_opacity=0.6,
                    popup=f"""
                    <b>{city} ({state})</b><br>
                    Year: {year}<br>
                    Predicted Total IPC Crimes: {int(pred)}<br>
                    Data Type: Predicted
                    """,
                    tooltip=city
                ).add_to(m)

    Path("outputs").mkdir(exist_ok=True)
    map_path = "outputs/city_comparison_map.html"
    m.save(map_path)

    return {"map_path": map_path}


def build_classification_dataset():
    df = load_raw()
    df = filter_states(df, FOCUS_STATES)

    id_vars = ["STATE/UT", "YEAR"]
    crime_cols = [c for c in df.columns if c not in id_vars]

    long_df = df.melt(
        id_vars=id_vars,
        value_vars=crime_cols,
        var_name="Crime_Type",
        value_name="Crime_Count"
    )

    def classify(count):
        if count < 300:
            return "Low"
        elif count < 1500:
            return "Medium"
        else:
            return "High"

    long_df["Severity"] = long_df["Crime_Count"].apply(classify)

    return long_df


def train_catboost_classifier():
    if CatBoostClassifier is None:
        return {"error": "CatBoost classifier is not installed properly."}

    data = build_classification_dataset()

    X = data[["STATE/UT", "YEAR", "Crime_Type"]]
    y = data["Severity"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    model = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.1,
        verbose=100
    )

    cat_features = [0, 2]
    model.fit(X, y_encoded, cat_features=cat_features)

    pred = model.predict(X)
    pred = np.array(pred).astype(int).flatten()

    accuracy = float((pred == y_encoded).mean())

    Path("models").mkdir(exist_ok=True)

    joblib.dump(model, "models/catboost_classifier.pkl")
    joblib.dump(le, "models/label_encoder.pkl")

    return {
        "accuracy": round(accuracy, 3),
        "rows_used": len(data),
        "model_path": "models/catboost_classifier.pkl"
    }


def predict_crime_severity(state, year, crime_type):
    state = normalize_state_name(state)

    if not is_allowed_state(state):
        return {"error": "Only Tamil Nadu and Karnataka allowed"}

    if not os.path.exists("models/catboost_classifier.pkl"):
        return {"error": "Train classifier first"}

    model = joblib.load("models/catboost_classifier.pkl")
    le = joblib.load("models/label_encoder.pkl")

    X = pd.DataFrame([{
        "STATE/UT": state,
        "YEAR": int(year),
        "Crime_Type": crime_type
    }])

    pred = model.predict(X)
    pred_value = int(np.array(pred).flatten()[0])
    label = le.inverse_transform([pred_value])[0]

    return {
        "state": state,
        "year": int(year),
        "crime_type": crime_type,
        "severity": label
    }