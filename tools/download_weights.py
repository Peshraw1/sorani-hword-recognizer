"""Downloads the trained weights listed in weights/config.json from the GitHub release and checks them.

  python tools/download_weights.py
The files are checked against the SHA-256 sums in config.json; files that are already present and correct are kept.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = "Peshraw1/sorani-hword-recognizer"
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    cfg = json.loads((WEIGHTS / "config.json").read_text(encoding="utf-8"))
    tag = "v" + cfg.get("version", "1.0.0")
    if REPO.startswith("<"):
        sys.exit("The download address is not set yet (REPO in tools/download_weights.py). "
                 "Copy the weight files into the weights folder by hand.")
    for m in cfg["models"]:
        dst = WEIGHTS / m["file"]
        if dst.is_file() and sha256(dst) == m["sha256"]:
            print(f"{m['file']}: already present")
            continue
        url = f"https://github.com/{REPO}/releases/download/{tag}/{m['file']}"
        tmp = dst.with_suffix(".part")
        print(f"downloading {url}")

        def hook(blocks, bs, total):
            if total > 0:
                print(f"\r  {min(100, blocks * bs * 100 // total):3d}%", end="", flush=True)

        urllib.request.urlretrieve(url, tmp, hook)
        print()
        if sha256(tmp) != m["sha256"]:
            tmp.unlink()
            sys.exit(f"{m['file']}: checksum does not match, download discarded")
        tmp.replace(dst)
        print(f"{m['file']}: ok")


if __name__ == "__main__":
    main()
