import joblib
import pandas as pd

model = joblib.load("models/model.pkl")
house = pd.DataFrame([{
    "MedInc": 5.0, "HouseAge": 20, "AveRooms": 6.0, "AveBedrms": 1.0,
    "Population": 1500, "AveOccup": 3.0, "Latitude": 34.0, "Longitude": -118.0,
}])
print(f"Predicted price: ${model.predict(house)[0] * 100000:,.0f}")
