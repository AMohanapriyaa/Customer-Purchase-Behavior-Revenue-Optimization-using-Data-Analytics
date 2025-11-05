# ------------------------------
# Customer Purchase Behavior Analysis Project
# ------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("online_retail.csv", encoding='latin1')

print("✅ Dataset loaded successfully!")
print(df.head(), "\n")

# Data info
print("Dataset Info:")
print(df.info(), "\n")

# Drop null CustomerIDs
df = df.dropna(subset=['CustomerID'])

# Remove duplicates
df = df.drop_duplicates()

# Remove invalid Quantity or Price
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

# Add TotalPrice column
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

# EDA
top_products = df.groupby('Description')['TotalPrice'].sum().sort_values(ascending=False).head(10)
print("\nTop 10 Products by Sales:\n", top_products)

plt.figure(figsize=(10,5))
sns.barplot(x=top_products.values, y=top_products.index, palette='viridis')
plt.title("Top 10 Products by Sales")
plt.xlabel("Sales")
plt.ylabel("Product")
plt.tight_layout()
plt.show()

# RFM Analysis
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'count',
    'TotalPrice': 'sum'
}).rename(columns={'InvoiceDate': 'Recency', 'InvoiceNo': 'Frequency', 'TotalPrice': 'Monetary'})

print("\nRFM Head:\n", rfm.head())

plt.figure(figsize=(12,4))
for i, col in enumerate(['Recency', 'Frequency', 'Monetary']):
    plt.subplot(1, 3, i+1)
    sns.histplot(rfm[col], bins=20, kde=True)
    plt.title(col)
plt.tight_layout()
plt.show()

df.to_csv("cleaned_online_retail.csv", index=False)
print("✅ Cleaned dataset saved as 'cleaned_online_retail.csv'")
print("\n🎯 Project Completed Successfully!")
