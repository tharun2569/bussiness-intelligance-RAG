
import pandas as pd

# Load business knowledge
knowledge = pd.read_csv("data/business_knowledge.csv")

# Display all information
print("BUSINESS KNOWLEDGE")
print(knowledge)

# Display total knowledge records
print("\nTotal records:", len(knowledge))

# Display topics
print("\nAvailable topics:")
print(knowledge["topic"].tolist())
