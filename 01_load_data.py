import pandas as pd

df = pd.read_excel("data/PGCB_date_power_demand.xlsx")

print(df.shape)
print(df.columns.tolist())
print(df.head())
print(df.info())