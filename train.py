import os
import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor

params = yaml.safe_load(open("params.yaml"))["train"]

train = pd.read_csv("data/processed/train.csv")
X = train.drop(columns=["MedHouseVal"])
y = train["MedHouseVal"]

model = RandomForestRegressor(
    n_estimators=params["n_estimators"],
    max_depth=params["max_depth"],
    random_state=42,
    n_jobs=-1,
).fit(X, y)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/model.pkl")
print("Model saved to models/model.pkl")
