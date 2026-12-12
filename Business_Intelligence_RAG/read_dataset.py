
import pandas as pd

# Read the sales dataset
df = pd.read_csv("data/sales.csv")

# Display the dataset
print(df)

# Count total records
print("Total records:", len(df))

# Display column names
print("Columns:", df.columns.tolist())
