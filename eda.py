# ============================
# Exploratory Data Analysis
# ============================

import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# Load Dataset
# ----------------------------
file = "Dataset for Data Analytics.csv"

df = pd.read_csv(file)

print("=" * 60)
print("DATASET PREVIEW")
print("=" * 60)
print(df.head())

# ----------------------------
# Basic Information
# ----------------------------
print("\nDataset Shape")
print(df.shape)

print("\nColumn Names")
print(df.columns.tolist())

print("\nData Types")
print(df.dtypes)

print("\nMissing Values")
print(df.isnull().sum())

# ----------------------------
# Descriptive Statistics
# ----------------------------
print("\nDescriptive Statistics")
print(df.describe(include="all"))

# ----------------------------
# Mean Median Count
# ----------------------------
numeric = df.select_dtypes(include="number")

print("\nMean")
print(numeric.mean())

print("\nMedian")
print(numeric.median())

print("\nCount")
print(numeric.count())

# ----------------------------
# Duplicate Records
# ----------------------------
print("\nDuplicate Rows :", df.duplicated().sum())

# ----------------------------
# Outlier Detection (IQR)
# ----------------------------
print("\nOutlier Report")

for col in numeric.columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print(f"{col} : {len(outliers)} outliers")

# ----------------------------
# Correlation
# ----------------------------
print("\nCorrelation Matrix")
print(numeric.corr())

# ----------------------------
# Histogram
# ----------------------------
numeric.hist(figsize=(12,8))
plt.tight_layout()
plt.show()

# ----------------------------
# Boxplots
# ----------------------------
for col in numeric.columns:
    plt.figure(figsize=(5,4))
    plt.boxplot(df[col].dropna())
    plt.title(col)
    plt.show()

# ----------------------------
# Observation Summary
# ----------------------------
print("\n============================")
print("EDA COMPLETED SUCCESSFULLY")
print("============================")
print(f"Rows : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")
print(f"Missing Values : {df.isnull().sum().sum()}")
print(f"Duplicate Rows : {df.duplicated().sum()}")