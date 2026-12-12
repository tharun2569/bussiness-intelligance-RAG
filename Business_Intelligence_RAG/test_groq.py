
import os
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if api_key:
    print("Groq API key loaded successfully!")
else:
    print("API key not found. Check your .env file.")
