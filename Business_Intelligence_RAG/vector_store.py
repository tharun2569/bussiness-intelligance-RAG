
import numpy as np
import faiss

# Step 1: Load saved embeddings
embeddings = np.load("data/embeddings.npy")

# Step 2: Get embedding dimensions
dimension = embeddings.shape[1]

# Step 3: Create FAISS index
index = faiss.IndexFlatL2(dimension)

# Step 4: Add embeddings to FAISS
index.add(embeddings.astype("float32"))

# Step 5: Display index information
print("FAISS index created successfully!")
print("Total vectors stored:", index.ntotal)
print("Vector dimensions:", dimension)

# Step 6: Save FAISS index
faiss.write_index(index, "data/business.index")

print("FAISS index saved successfully!")
