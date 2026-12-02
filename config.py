import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 2000))      # characters (~500 tokens)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))  # characters (~50 tokens)
TOP_K = int(os.getenv("TOP_K", 4))
EMBED_BATCH_SIZE = 16

MIN_SCORE = float(os.getenv("MIN_SCORE", 0.45))       
NUM_CTX = int(os.getenv("NUM_CTX", 4096))            
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.2))   
SUMMARY_WINDOW_CHARS = int(os.getenv("SUMMARY_WINDOW_CHARS", 6000))

for d in (UPLOAD_DIR, INDEX_DIR):
    d.mkdir(parents=True, exist_ok=True)