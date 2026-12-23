from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

# Load saved model
with open("house_model.pkl", "rb") as file:
    model = pickle.load(file)

app = FastAPI(title="House Price Predictor API")

class HouseFeatures(BaseModel):
    MedInc: float      # Median income in block
    HouseAge: float    # Median house age
    AveRooms: float    # Average number of rooms
    AveBedrms: float   # Average number of bedrooms
    Population: float  # Block population
    AveOccup: float    # Average house occupancy
    Latitude: float    # Block latitude
    Longitude: float   # Block longitude

@app.post("/predict")
def predict_price(features: HouseFeatures):
    data = pd.DataFrame([features.dict()])
    prediction = model.predict(data)[0]

    # MedHouseVal is in units of $100,000
    price_usd = prediction * 100000

    return {
        "predicted_price_usd": round(float(price_usd), 2),
        "raw_model_output": round(float(prediction), 4)
    }