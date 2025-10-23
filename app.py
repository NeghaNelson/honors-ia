from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

app = Flask(__name__)

# -----------------------------
# Load model and label encoder
# -----------------------------
with open("models/disease_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# -----------------------------
# Load symptom list from dataset
# -----------------------------
data = pd.read_csv("data/symptoms_data.csv")
symptoms = sorted({s for s in data[data.columns[1:]].values.flatten() if pd.notna(s)})

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        selected_symptom = request.form.get("symptom")
        if selected_symptom:
            # Create input vector of all symptoms
            input_vector = [0] * len(symptoms)
            if selected_symptom in symptoms:
                input_vector[symptoms.index(selected_symptom)] = 1

            # Predict
            pred_idx = model.predict([input_vector])[0]
            prediction = le.inverse_transform([pred_idx])[0]

    return render_template("index.html", symptoms=symptoms, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
