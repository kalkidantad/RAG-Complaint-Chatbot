#!/usr/bin/env python3
"""Download the CFPB consumer complaints CSV."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import urllib.request

from src.config import CFPB_DOWNLOAD_URL, RAW_DATA_DIR


def download(url: str, destination: Path, chunk_size: int = 8 * 1024 * 1024) -> None:
    """Stream-download a large file with progress."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    print(f"Destination: {destination}")
    print("Warning: full dataset is ~8.9 GB. Use --sample-rows for quick local testing.")

    with urllib.request.urlopen(url) as response, open(destination, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                print(f"\rProgress: {pct:.1f}% ({downloaded / 1e9:.2f} GB)", end="")
        print("\nDownload complete.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download CFPB complaint data")
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_DATA_DIR / "complaints.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--url",
        default=CFPB_DOWNLOAD_URL,
        help="CFPB complaints CSV URL",
    )
    args = parser.parse_args()

    if args.output.exists():
        print(f"File already exists: {args.output}")
        return 0

    try:
        download(args.url, args.output)
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
