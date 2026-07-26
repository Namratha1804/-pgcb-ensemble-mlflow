import pandas as pd

df = pd.read_excel("data/PGCB_date_power_demand.xlsx")
df = df.sort_values("datetime").reset_index(drop=True)
df = df.drop_duplicates(subset="datetime", keep="first")

sparse_cols = ["wind", "solar", "india_adani", "nepal"]
df[sparse_cols] = df[sparse_cols].fillna(0)

df = df[df["demand_mw"] <= 20000].reset_index(drop=True)
df = df.set_index("datetime")
df["hour"] = df.index.hour
df["day_of_week"] = df.index.dayofweek
df["month"] = df.index.month
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
df["is_peak"] = df["remarks"].isin(["Evening_Peak", "Day_Peak"]).astype(int)
df["demand_lag_1h"] = df["demand_mw"].shift(1)
df["demand_lag_24h"] = df["demand_mw"].shift(24)
df["demand_lag_168h"] = df["demand_mw"].shift(168)
df["demand_roll_mean_24h"] = df["demand_mw"].rolling(window=24).mean()
df["demand_roll_std_24h"] = df["demand_mw"].rolling(window=24).std()
df = df.dropna(subset=["demand_lag_1h", "demand_lag_24h", "demand_lag_168h", "demand_roll_mean_24h"])
df.to_csv("data/pgcb_features.csv")
print("Final shape:", df.shape)
print(df.columns.tolist())