# ==========================================================
# Disease Prediction App - Single File Version (All-in-One)
# Required libraries: pip install flask scikit-learn numpy
# Run with: python disease_prediction_single.py
# Open in browser: http://127.0.0.1:5000
# ==========================================================

from flask import Flask, render_template_string, request
import numpy as np
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# Symptoms list (order must match training data)
SYMPTOMS = [
    ("fever", "Fever (तापेचे लक्षण)"),
    ("cough", "Cough (खोकला)"),
    ("fatigue", "Fatigue (थकवा)"),
    ("headache", "Headache (डोकेदुखी)"),
    ("shortness_of_breath", "Shortness of breath (श्वास घेण्यास त्रास)"),
    ("body_ache", "Body ache (अंगदुखी)"),
    ("sore_throat", "Sore throat (घसा खवखवणे)"),
    ("nausea", "Nausea / Vomiting (मळमळ / उलटी)")
]

# Built-in dataset so the app runs immediately without missing files
X_train = np.array([
    [1, 1, 1, 1, 0, 1, 0, 0],  # Flu
    [1, 1, 1, 0, 0, 1, 1, 0],  # Flu
    [0, 1, 0, 0, 0, 0, 1, 0],  # Common Cold
    [0, 1, 1, 1, 0, 0, 1, 0],  # Common Cold
    [1, 1, 1, 0, 1, 0, 0, 0],  # Respiratory Infection
    [1, 1, 1, 1, 1, 1, 1, 0],  # Respiratory Infection
    [1, 0, 1, 1, 0, 1, 0, 1],  # Viral Fever
    [1, 0, 1, 1, 0, 0, 0, 1],  # Viral Fever
    [0, 0, 1, 1, 0, 0, 0, 1],  # Migraine
    [0, 0, 1, 0, 0, 0, 0, 1],  # Stomach Infection
])

y_train = np.array([
    "Influenza (Flu)",
    "Influenza (Flu)",
    "Common Cold",
    "Common Cold",
    "Respiratory Infection",
    "Respiratory Infection",
    "Viral Fever",
    "Viral Fever",
    "Migraine",
    "Stomach Infection"
])

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

ADVICE = {
    "Influenza (Flu)": "Purshi vishranti ghya, bharpoor pani pya ani doctoranna bheta.",
    "Common Cold": "Garam pani, vaf (steam) ghya ani aaram kara.",
    "Respiratory Infection": "Mask vapra, aaram kara ani lakshane vadhlyas tatkal doctorancha salla ghya.",
    "Viral Fever": "Tapache niyamit mapan kara, liquids ghya ani blood test sathi doctoranna bheta.",
    "Migraine": "Shant ani andharya kholit aaram kara, screen time kami kara.",
    "Stomach Infection": "ORS, ukalun gar kelele pani ani halka aahar ghya."
}

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Disease Prediction Using Machine Learning</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: Arial, sans-serif;
      background: #f2f5f9;
      margin: 0;
      padding: 30px 16px;
      color: #222;
    }
    .card {
      max-width: 680px;
      margin: 0 auto;
      background: #fff;
      padding: 28px;
      border-radius: 12px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
    }
    h1 {
      font-size: 24px;
      margin: 0 0 8px;
      color: #1a3c6e;
    }
    p.subtitle {
      margin: 0 0 20px;
      color: #555;
      font-size: 14px;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
      margin-bottom: 20px;
    }
    label.item {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 10px 12px;
      border: 1px solid #d7dfe8;
      border-radius: 8px;
      cursor: pointer;
      background: #fafcff;
    }
    label.item:hover {
      border-color: #2f6fde;
      background: #f0f5ff;
    }
    button {
      background: #2f6fde;
      color: #fff;
      border: none;
      padding: 12px 24px;
      font-size: 16px;
      border-radius: 8px;
      cursor: pointer;
      width: 100%;
    }
    button:hover {
      background: #2457b3;
    }
    .result {
      margin-top: 20px;
      padding: 16px;
      border-radius: 8px;
      background: #eaf4ff;
      border-left: 4px solid #2f6fde;
    }
    .error {
      margin-top: 16px;
      padding: 12px;
      border-radius: 8px;
      background: #ffecec;
      color: #b00020;
      border-left: 4px solid #b00020;
    }
    .note {
      margin-top: 18px;
      font-size: 12px;
      color: #666;
    }
  </style>
</head>
<body>
  <div class="card">
    <h1>Disease Prediction App</h1>
    <p class="subtitle">Tumhala asleli lakshane (symptoms) nivda ani Predict var click kara.</p>

    <form method="POST">
      <div class="grid">
        {% for key, label in symptoms %}
        <label class="item">
          <input type="checkbox" name="{{ key }}" value="1" {% if key in selected %}checked{% endif %}>
          <span>{{ label }}</span>
        </label>
        {% endfor %}
      </div>
      <button type="submit">Predict Disease</button>
    </form>

    {% if error %}
      <div class="error">{{ error }}</div>
    {% endif %}

    {% if prediction %}
      <div class="result">
        <strong>Predicted Condition:</strong> {{ prediction }}<br><br>
        <strong>Basic Advice:</strong> {{ advice }}
      </div>
    {% endif %}

    <p class="note">Note: Ha ek educational Machine Learning demo project aahe. Kharya aajarasathi doctorancha salla ghene avashyak aahe.</p>
  </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    advice = None
    selected = []
    error = None

    if request.method == "POST":
        features = []
        for key, _ in SYMPTOMS:
            if request.form.get(key) == "1":
                features.append(1)
                selected.append(key)
            else:
                features.append(0)

        if sum(features) == 0:
            error = "Krupaya kiman ek lakshan (symptom) nivda."
        else:
            pred = model.predict([features])[0]
            prediction = pred
            advice = ADVICE.get(pred, "Krupaya doctorancha salla ghya.")

    return render_template_string(
        HTML_TEMPLATE,
        symptoms=SYMPTOMS,
        prediction=prediction,
        advice=advice,
        selected=selected,
        error=error
    )

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
