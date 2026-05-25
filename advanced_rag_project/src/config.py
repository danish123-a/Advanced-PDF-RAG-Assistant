import os
from dotenv import load_dotenv

load_dotenv()

# Changed from OPENAI_API_KEY to GEMINI_API_KEY
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") 
VECTOR_DB_DIR = "./chroma_db"
DATA_DIR = "./data"