import os, json

import pandas as pd

csv_path = r'C:\Users\tariq\OneDrive\Documents\ihsaan\Independent Research\eRisk26-datasets\erisk_depression.csv'

df = pd.read_csv(csv_path)
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Label distribution:")
print(df['label'].value_counts() if 'label' in df.columns else "No label column found")
print(df.head(2))