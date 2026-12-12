
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# Step 1: Load business knowledge
knowledge = pd.read_csv("data/business_knowledge.csv")

# Step 2: Convert CSV rows into documents
documents = []

for index, row in knowledge.iterrows():
    document = f"Topic: {row['topic']}. Content: {row['content']}"
    documents.append(document)

# Step 3: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 4: Generate embeddings
embeddings = model.encode(
    documents,
    convert_to_numpy=True
)

# Step 5: Display results
print("Total documents:", len(documents))
print("Embedding shape:", embeddings.shape)

# Step 6: Save embeddings
np.save("data/embeddings.npy", embeddings)

print("Embeddings saved successfully!")
