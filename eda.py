import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset (Corrected Path)
# We use 'data/loan_approval_dataset.csv' because the file is inside the 'data' folder
df = pd.read_csv('data/loan_approval_dataset.csv')

# First five rows of the dataset
print("--- First 5 Rows ---")
print(df.head())

# Check data info
print("\n--- Data Info ---")
print(df.info())

# Descriptive Statistics
print("\n--- Statistics ---")
print(df.describe())

print(df.isnull().sum())
