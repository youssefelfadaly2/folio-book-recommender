"""
Downloads the publicly available Goodbooks-10k dataset CSV files into data/raw/.
Source: https://github.com/zygmuntz/goodbooks-10k
"""

import sys
from pathlib import Path
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import GOODBOOKS_FILES, RAW_DATA_DIR


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 256) -> None:
    """Download a single file with simple progress logging."""
    print(f"Downloading {dest.name} from {url} ...")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total_bytes = int(response.headers.get("content-length", 0))
    downloaded = 0

    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)

    mb = downloaded / (1024 * 1024)
    if total_bytes:
        print(f"  -> Saved {dest.name} ({mb:.2f} MB)")
    else:
        print(f"  -> Saved {dest.name} ({mb:.2f} MB)")


def download_goodbooks(force: bool = False) -> None:
    """Download all required Goodbooks-10k CSV files if not already present."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in GOODBOOKS_FILES.items():
        dest = RAW_DATA_DIR / filename
        if dest.exists() and not force and dest.stat().st_size > 0:
            mb = dest.stat().st_size / (1024 * 1024)
            print(f"[SKIP] {filename} already exists ({mb:.2f} MB)")
            continue
        download_file(url, dest)
    print("All Goodbooks-10k raw files are ready!")


if __name__ == "__main__":
    download_goodbooks()
