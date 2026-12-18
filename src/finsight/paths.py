"""Project paths, resolved from the repo root so scripts work from any directory."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

QA10K_RAW = RAW_DIR / "financial_qa_10k.jsonl"
FINANCEBENCH_RAW = RAW_DIR / "financebench.jsonl"
MANIFEST = RAW_DIR / "manifest.json"
