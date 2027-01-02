from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

CHROMA_PATH = os.getenv("CHROMA_PATH")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

TOP_K = int(os.getenv("TOP_K", "4"))


UPLOAD_PATH = Path(
    os.getenv("UPLOAD_PATH", "./data/uploads")
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

TEMPERATURE = float(
    os.getenv("TEMPERATURE", "0.3")
)

# Squared L2 cutoff calibrated for lectures + qwen3-embedding:0.6b.
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.97"))
