"""Application settings, read from environment variables (and an optional .env file)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(" #", 1)[0].strip().strip('"').strip("'")
        if value:  # a blank placeholder like ANTHROPIC_API_KEY= must not count as a credential
            os.environ.setdefault(key.strip(), value)


_load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "assistant.db"

# Retrieval: hybrid BM25 keyword search + local semantic embeddings
EMBEDDINGS_ENABLED = _bool("EMBEDDINGS_ENABLED", True)
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
MODEL_CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", BASE_DIR / ".models"))

# Claude
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.environ.get("CLAUDE_EFFORT", "medium")  # low | medium | high | xhigh | max
MAX_TOOL_ROUNDS = int(os.environ.get("MAX_TOOL_ROUNDS", "8"))

# Chat engine: "auto" uses Claude when it is configured and reachable and falls back to the offline
# brochure engine otherwise; "claude" never falls back; "local" never calls Claude (no API key needed).
CHAT_ENGINE = os.environ.get("CHAT_ENGINE", "auto").strip().lower()
if CHAT_ENGINE not in ("auto", "claude", "local"):
    CHAT_ENGINE = "auto"
# Optional local model (Ollama) that adds a short consultant summary to offline answers.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_ENABLED = _bool("OLLAMA_ENABLED", True)

# Auth
SESSION_TTL_HOURS = int(os.environ.get("SESSION_TTL_HOURS", "12"))
COOKIE_SECURE = _bool("COOKIE_SECURE", False)  # set true when served over HTTPS
# Self-registration from the sign-in page. Set false to close it; then only the very first
# account can be created there, and later ones with scripts/create_user.py.
ALLOW_SIGNUP = _bool("ALLOW_SIGNUP", True)

# Documents
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "60"))

# Vehicle names recognised when tagging brochures (canonical name -> aliases).
KNOWN_MODELS: dict[str, list[str]] = {
    "Alcazar": ["alcazar"],
    "Creta": ["creta"],
    "i20": ["i20", "i-20", "i 20"],
    "Aura": ["aura"],
    "Venue": ["venue"],
    "Verna": ["verna"],
    "Exter": ["exter"],
    "Grand i10 Nios": ["grand i10", "i10 nios", "nios"],
    "Tucson": ["tucson"],
    "Kona Electric": ["kona"],
    "Ioniq 5": ["ioniq 5", "ioniq5", "ioniq"],
}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
