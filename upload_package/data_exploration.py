
import pandas as pd
from pathlib import Path

# Project dataset path
DATA_PATH = Path("data") / "jena_climate_2009_2016.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Dataset information
print("\n========== DATASET INFORMATION ==========")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# Column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# First five records
print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

# Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)
# Convert Date Time into datetime format
df["Date Time"] = pd.to_datetime(
    df["Date Time"],
    format="%d.%m.%Y %H:%M:%S"
)

print("\n========== DATE RANGE ==========")
print("Start date:", df["Date Time"].min())
print("End date:", df["Date Time"].max())

print("\n========== TIME INTERVAL ==========")
print(df["Date Time"].diff().value_counts().head())