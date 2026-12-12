
import pandas as pd

# Load dataset
df = pd.read_csv("data/sales.csv")

# Check missing values
print("Missing values before cleaning:")
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows with missing values
df = df.dropna()

# Save cleaned dataset
df.to_csv("data/clean_sales.csv", index=False)

print("\nCleaning completed!")
print("Total records after cleaning:", len(df))
print("Cleaned dataset saved successfully!")
