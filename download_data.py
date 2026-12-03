from sklearn.datasets import fetch_california_housing

df = fetch_california_housing(as_frame=True).frame
df.to_csv("data/raw/house.csv", index=False)
print(f"Saved data/raw/house.csv with {len(df)} rows and {df.shape[1]} columns")
