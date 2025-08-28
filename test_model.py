import joblib

# Load the saved model
model = joblib.load("models/model.pkl")

# Class names (same order as training target: 0, 1, 2)
iris_classes = ["Setosa", "Versicolor", "Virginica"]

# Example input: Iris flower features
sample = [[5.1, 3.5, 1.4, 0.2]]  # Known Iris-setosa sample

# Make prediction
prediction = model.predict(sample)[0]   # get single prediction
print("Predicted class index:", prediction)
print("Predicted flower name:", iris_classes[prediction])
