from fastapi import FastAPI
import joblib

# Initialize API
app = FastAPI()

# Load trained model
model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {"message": "Stock Prediction API running"}

@app.post("/predict")
def predict(data: dict):
    features = data["features"]
    prediction = model.predict([features])
    return {"prediction": float(prediction[0])}