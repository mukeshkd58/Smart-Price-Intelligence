import pandas as pd

print("Running EDA...")

df = pd.read_csv("data/clean_products.csv")

print("\nShape:", df.shape)
print("\nColumns:", df.columns)

print("\nMissing values:\n", df.isnull().sum())

print("\nSummary stats:\n", df.describe())

print("\nFirst 5 rows:\n", df.head())