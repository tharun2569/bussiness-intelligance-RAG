
import os
import pandas as pd
import numpy as np
import faiss

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# STEP 1: Load API key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found. Check your .env file.")

# STEP 2: Connect to Groq
client = Groq(api_key=api_key)

# STEP 3: Load business knowledge
knowledge = pd.read_csv("data/business_knowledge.csv")

documents = []

for index, row in knowledge.iterrows():
    document = f"Topic: {row['topic']}. Content: {row['content']}"
    documents.append(document)

# STEP 4: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# STEP 5: Load FAISS database
vector_index = faiss.read_index("data/business.index")

print("\n================================")
print(" BUSINESS INTELLIGENCE ASSISTANT")
print("================================")

# STEP 6: Ask user questions
while True:

    question = input("\nAsk your business question (or type exit): ")

    if question.lower() == "exit":
        print("Thank you for using our chatbot!")
        break

    if not question.strip():
        print("Please enter a question.")
        continue

    # STEP 7: Convert question into embedding
    question_embedding = model.encode(
        [question],
        convert_to_numpy=True
    )

    # STEP 8: Retrieve relevant documents
    distances, indices = vector_index.search(
        question_embedding.astype("float32"),
        3
    )

    retrieved_documents = []

    for i in indices[0]:
        if i >= 0:
            retrieved_documents.append(documents[i])

    context = "\n".join(retrieved_documents)

    # STEP 9: Generate answer using Groq
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a Business Intelligence Assistant. "
                    "Answer using only the provided business context. "
                    "If the answer is not available in the context, "
                    "say: I could not find this information in the "
                    "business knowledge dataset. Do not invent facts."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Business context:\n{context}\n\n"
                    f"User question: {question}"
                )
            }
        ],
       
    )

    # STEP 10: Display answer
    answer = response.choices[0].message.content

    print("\nBUSINESS ASSISTANT:")
    print(answer)
