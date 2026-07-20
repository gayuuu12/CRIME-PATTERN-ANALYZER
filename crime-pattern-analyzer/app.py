from flask import Flask, render_template, request, send_from_directory
import os
import pandas as pd

from src.pipeline import (
    list_states,
    load_raw,
    train_catboost_classifier,
    predict_crime_severity,
    prophet_forecast_total_ipc,
    prophet_forecast_state_total_ipc,
    build_folium_map,
    compare_two_states_top_crimes,
    gru_forecast_next_years
)

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/train", methods=["GET", "POST"])
def train():
    result = None

    if request.method == "POST":
        try:
            result = train_catboost_classifier()

            # save training result for dashboard
            pd.DataFrame([result]).to_csv("outputs/train_output.csv", index=False)

        except Exception as e:
            result = {"error": f"Training failed: {str(e)}"}

    return render_template("train.html", result=result)


@app.route("/classification", methods=["GET", "POST"])
def classification():
    states = list_states()
    result = None

    crime_types = [
        "MURDER",
        "RAPE",
        "KIDNAPPING & ABDUCTION",
        "ROBBERY",
        "BURGLARY",
        "THEFT",
        "RIOTS",
        "CHEATING",
        "ARSON",
        "HURT/GREVIOUS HURT",
        "DOWRY DEATHS",
        "CRUELTY BY HUSBAND OR HIS RELATIVES",
        "OTHER IPC CRIMES"
    ]

    if request.method == "POST":
        state = request.form.get("state", "").strip()
        year = request.form.get("year", "").strip()
        crime_type = request.form.get("crime_type", "").strip()

        if not state or not year or not crime_type:
            result = {"error": "Please fill all fields."}
        else:
            try:
                result = predict_crime_severity(state, year, crime_type)

                if "error" not in result:
                    pd.DataFrame([result]).to_csv("outputs/classification_output.csv", index=False)

            except Exception as e:
                result = {"error": f"Prediction failed: {str(e)}"}

    return render_template(
        "classification.html",
        states_list=states,
        crime_types=crime_types,
        result=result
    )


@app.route("/forecast", methods=["GET", "POST"])
def forecast():
    result = None
    states = list_states()
    forecast_rows = []

    if request.method == "POST":
        periods_text = request.form.get("periods", "18").strip()
        state = request.form.get("state", "").strip()

        try:
            periods = int(periods_text)
            if periods < 1:
                periods = 1
            if periods > 30:
                periods = 30

            if state:
                result = prophet_forecast_state_total_ipc(state=state, periods=periods)
            else:
                result = prophet_forecast_total_ipc(periods=periods)

            if "error" not in result:
                pd.DataFrame([{
                    "state": result.get("state", ""),
                    "csv_path": result.get("csv_path", ""),
                    "graph_path": result.get("graph_path", ""),
                    "preview": result.get("preview", "")
                }]).to_csv("outputs/forecast_output.csv", index=False)

                preview_text = result.get("preview", "")
                lines = preview_text.strip().split("\n")

                for line in lines[1:]:
                    cols = line.split()
                    if len(cols) >= 4:
                        forecast_rows.append({
                            "year": cols[0][:4],
                            "prediction": cols[1],
                            "lower": cols[2],
                            "upper": cols[3]
                        })

        except Exception as e:
            result = {"error": f"Forecast failed: {str(e)}"}

    return render_template(
        "forecast.html",
        result=result,
        states_list=states,
        forecast_rows=forecast_rows
    )

@app.route("/map", methods=["GET", "POST"])
def map_view():
    result = None

    if request.method == "POST":
        year_text = request.form.get("year", "").strip()

        if not year_text:
            result = {"error": "Please enter a year."}
        else:
            try:
                year = int(year_text)
                result = build_folium_map(year)

                if "error" not in result:
                    pd.DataFrame([{
                        "year": year,
                        "map_path": result.get("map_path", "")
                    }]).to_csv("outputs/map_output.csv", index=False)

            except Exception as e:
                result = {"error": f"Map generation failed: {str(e)}"}

    return render_template("folium.html", result=result)


@app.route("/gru", methods=["GET", "POST"])
def gru():
    result = None

    if request.method == "POST":
        years_text = request.form.get("years", "18").strip()

        try:
            years = int(years_text)
            if years < 1:
                years = 1
            if years > 30:
                years = 30

            result = gru_forecast_next_years(n_years=years)

            if "error" not in result:
                pd.DataFrame(result["rows"]).to_csv("outputs/gru_output.csv", index=False)

        except Exception as e:
            result = {"error": f"GRU forecast failed: {str(e)}"}

    return render_template("gru.html", result=result)


@app.route("/crime-types", methods=["GET", "POST"])
def crime_types():
    result = None
    states = list_states()

    if request.method == "POST":
        state1 = request.form.get("state1", "").strip()
        state2 = request.form.get("state2", "").strip()

        if not state1 or not state2:
            result = {"error": "Please select both states."}
        else:
            try:
                df = load_raw()
                result = compare_two_states_top_crimes(df, state1, state2)

                if "error" not in result:
                    rows = []

                    for k, v in result["A"]["top5"].items():
                        rows.append({
                            "state": result["A"]["state"],
                            "crime_type": k,
                            "count": v
                        })

                    for k, v in result["B"]["top5"].items():
                        rows.append({
                            "state": result["B"]["state"],
                            "crime_type": k,
                            "count": v
                        })

                    pd.DataFrame(rows).to_csv("outputs/crime_types_output.csv", index=False)

            except Exception as e:
                result = {"error": f"Crime-type analysis failed: {str(e)}"}

    return render_template("crime_types.html", states_list=states, result=result)


@app.route("/dashboard")
def dashboard():
    def read_one_row(path):
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                if not df.empty:
                    return df.iloc[0].to_dict()
            except Exception:
                pass
        return None

    def read_many_rows(path):
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                return df.to_dict(orient="records")
            except Exception:
                pass
        return []

    train_output = read_one_row("outputs/train_output.csv")
    classification_output = read_one_row("outputs/classification_output.csv")
    forecast_output = read_one_row("outputs/forecast_output.csv")
    map_output = read_one_row("outputs/map_output.csv")
    gru_output = read_many_rows("outputs/gru_output.csv")
    crime_types_output = read_many_rows("outputs/crime_types_output.csv")

    return render_template(
        "dashboard.html",
        train_output=train_output,
        classification_output=classification_output,
        forecast_output=forecast_output,
        map_output=map_output,
        gru_output=gru_output,
        crime_types_output=crime_types_output
    )


@app.route("/outputs/<path:filename>")
def outputs_file(filename):
    return send_from_directory("outputs", filename)


if __name__ == "__main__":
    app.run(debug=True)