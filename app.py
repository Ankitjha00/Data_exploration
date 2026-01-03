import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Dataset .csv")

# Rows & Columns
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Dataset Info
print("\nDataset Info:")
df.info()

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

for col in df.select_dtypes(include='object'):
    df[col].fillna(df[col].mode()[0], inplace=True)

# Convert data type
df['Aggregate rating'] = df['Aggregate rating'].astype(float)

# Distribution plot
plt.figure(figsize=(8,5))
sns.histplot(df['Aggregate rating'], bins=10, kde=True)
plt.title("Distribution of Aggregate Rating")
plt.xlabel("Aggregate Rating")
plt.ylabel("Count")
plt.show()

# Class imbalance
print("\nAggregate Rating Distribution:")
print(df['Aggregate rating'].value_counts())

# Count plot
plt.figure(figsize=(8,5))
sns.countplot(x='Aggregate rating', data=df)
plt.xticks(rotation=45)
plt.title("Class Distribution of Aggregate Rating")
plt.show()

