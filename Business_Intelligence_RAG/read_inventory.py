
import pandas as pd

# Load inventory dataset
inventory = pd.read_csv("data/inventory.csv")

# Display inventory
print("INVENTORY DETAILS")
print(inventory)

# Find products that need restocking
low_stock = inventory[
    inventory["stock_quantity"] <= inventory["reorder_level"]
]

print("\nPRODUCTS NEEDING RESTOCKING")
print(low_stock)

# Count low-stock products
print("\nTotal products needing restocking:", len(low_stock))
