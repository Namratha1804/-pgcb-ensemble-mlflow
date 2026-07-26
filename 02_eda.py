
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_excel("data/PGCB_date_power_demand.xlsx")
df = df.sort_values("datetime").reset_index(drop=True)

duplicate_count = df["datetime"].duplicated().sum()
print("Duplicate timestamps:", duplicate_count)

df = df.drop_duplicates(subset="datetime", keep="first")
print("Start date:", df["datetime"].min())
print("End date:", df["datetime"].max())
print("Total rows:", len(df))

sparse_cols = ["wind", "solar", "india_adani", "nepal"]
df[sparse_cols] = df[sparse_cols].fillna(0)

print(df["remarks"].value_counts(dropna=False))

print(df["demand_mw"].describe())
print(df[df["demand_mw"] > 20000][["datetime", "demand_mw"]])

df = df[df["demand_mw"] <= 20000].reset_index(drop=True)
print("Rows after removing outliers:", len(df))

plt.figure(figsize=(14, 5))
plt.plot(df["datetime"], df["demand_mw"])
plt.title("Bangladesh Hourly Electricity Demand (Cleaned)")
plt.xlabel("Date")
plt.ylabel("Demand (MW)")
plt.tight_layout()
plt.savefig("data/demand_trend_cleaned.png")
plt.show()