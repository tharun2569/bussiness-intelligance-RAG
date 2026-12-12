
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Step 1: Load business knowledge
knowledge = pd.read_csv("data/business_knowledge.csv")

# Step 2: Prepare documents
documents = []

for index, row in knowledge.iterrows():
    document = f"Topic: {row['topic']}. Content: {row['content']}"
    documents.append(document)

# Step 3: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 4: Load FAISS index
index = faiss.read_index("data/business.index")

# Step 5: Ask a question
question = "What is the return policy?"

# Step 6: Convert question into embedding
question_embedding = model.encode(
    [question],
    convert_to_numpy=True
)

# Step 7: Search FAISS
distances, indices = index.search(
    question_embedding.astype("float32"),
    3
)

# Step 8: Display retrieved documents
print("USER QUESTION:", question)
print("\nRETRIEVED INFORMATION:")

for i in indices[0]:
    print("\n", documents[i])
