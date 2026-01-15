from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model("model.h5")
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    features = [
        float(request.form["MedInc"]),
        float(request.form["HouseAge"]),
        float(request.form["AveRooms"]),
        float(request.form["Population"]),
        float(request.form["Latitude"]),
        float(request.form["Longitude"])
    ]

    scaled = scaler.transform([features])
    prediction = model.predict(scaled)[0][0]

    return render_template(
        "index.html",
        prediction_text=f"Predicted House Price: ${prediction * 100000:.2f}"
    )

if __name__ == "__main__":
    app.run()
