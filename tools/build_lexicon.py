"""Builds the word list of the app from the Sorani-HWord manifest.

  python tools/build_lexicon.py --manifest path/to/images_grayscale/manifest.csv --out lexicon/sorani_hword_words.txt
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sorani_hwr.text import normalize, to_standard  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="lexicon/sorani_hword_words.txt")
    a = ap.parse_args()
    with open(a.manifest, encoding="utf-8-sig", newline="") as f:
        words = {normalize(r["ground_truth"]) for r in csv.DictReader(f)}
    words = sorted(to_standard(w) for w in words if w)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"{len(words):,} words -> {a.out}")


if __name__ == "__main__":
    main()
