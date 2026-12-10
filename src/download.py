"""Download the TinyShakespeare dataset (~1.1 MB of plain text, public domain).

Usage:  python -m src.download
Writes data/tinyshakespeare.txt. The file is not committed to git.
"""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = Path(__file__).parent.parent / "data" / "tinyshakespeare.txt"

if __name__ == "__main__":
    if OUT.exists():
        print(f"{OUT} already exists ({OUT.stat().st_size:,} bytes)")
    else:
        urllib.request.urlretrieve(URL, OUT)
        print(f"downloaded {OUT} ({OUT.stat().st_size:,} bytes)")
