from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("models/model.pkl")

# Mapping from label to flower name
iris_classes = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        if any(f < 0 for f in features):
            return render_template("index.html", prediction_text="❌ Error: Values cannot be negative.")

        final_features = np.array([features])
        prediction = model.predict(final_features)[0]
        flower_name = iris_classes.get(prediction, "Unknown")

        return render_template("index.html", prediction_text=f"Predicted Iris species: {flower_name}")

    except ValueError:
        return render_template("index.html", prediction_text="❌ Error: Please enter valid numeric values.")

if __name__ == "__main__":
    app.run(debug=True)
