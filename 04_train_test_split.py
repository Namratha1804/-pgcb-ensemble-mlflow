import pandas as pd

df = pd.read_csv("data/pgcb_features.csv", index_col="datetime", parse_dates=True)

train = df[df.index < "2024-01-01"]
val = df[(df.index >= "2024-01-01") & (df.index < "2025-01-01")]
test = df[df.index >= "2025-01-01"]

print("Train shape:", train.shape)
print("Validation shape:", val.shape)
print("Test shape:", test.shape)

train.to_csv("data/train.csv")
val.to_csv("data/val.csv")
test.to_csv("data/test.csv")