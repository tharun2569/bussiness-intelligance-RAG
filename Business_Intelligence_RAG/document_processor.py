
import pandas as pd

# Load business knowledge
knowledge = pd.read_csv("data/business_knowledge.csv")

# Create an empty list
documents = []

# Convert each row into a text document
for index, row in knowledge.iterrows():

    document = f"Topic: {row['topic']}\nContent: {row['content']}"

    documents.append(document)

# Display documents
print("TOTAL DOCUMENTS:", len(documents))

print("\nFIRST DOCUMENT:")
print(documents[0])

print("\nSECOND DOCUMENT:")
print(documents[1])
