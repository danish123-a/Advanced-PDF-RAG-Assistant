import os
from dotenv import load_dotenv

load_dotenv()

# Disable ChromaDB telemetry to prevent ClientStartEvent errors in logs
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# Changed from OPENAI_API_KEY to GEMINI_API_KEY
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") 
VECTOR_DB_DIR = "./chroma_db"
DATA_DIR = "./data"