"""Parsed papers and uploads, kept on the local disk under DATA_DIR."""
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "./storage")).resolve()

CHUNK_PREFIX = "pdf_chunks/"
UPLOAD_PREFIX = "user_uploads/"
UPLOAD_CHUNK_PREFIX = "upload_file_chunks/"


def _path(key: str) -> Path:
    # Keys contain user input (arXiv IDs, file names): never leave DATA_DIR.
    path = (DATA_DIR / key).resolve()
    if not path.is_relative_to(DATA_DIR):
        raise ValueError(f"Invalid storage key: {key!r}")
    return path


def key_exists(key: str) -> bool:
    return _path(key).is_file()


def put_text(key: str, text: str) -> None:
    path = _path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_text(key: str) -> str:
    return _path(key).read_text(encoding="utf-8")


def store_file(local_path: str, key: str) -> None:
    path = _path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local_path, path)
