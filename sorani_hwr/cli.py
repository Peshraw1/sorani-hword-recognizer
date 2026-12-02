"""Command-line recognition.

  python -m sorani_hwr.cli word1.png word2.jpg
  python -m sorani_hwr.cli images_folder --lexicon --csv results.csv
"""
import argparse
import csv
import sys
from pathlib import Path

from .preprocess import read_image
from .recognizer import Recognizer

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    ap = argparse.ArgumentParser(description="Recognise handwritten Sorani word images.")
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("--weights", default=str(ROOT / "weights"))
    ap.add_argument("--seeds", type=int, nargs="*", help="models to use (default: all = ensemble)")
    ap.add_argument("--lexicon", action="store_true", help="use the word list")
    ap.add_argument("--lexicon-file", default=str(ROOT / "lexicon" / "sorani_hword_words.txt"))
    ap.add_argument("--strict", action="store_true", help="return only words from the word list")
    ap.add_argument("--penalty", type=float, default=20.0, help="penalty for strings not in the word list")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: automatic)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--csv", help="write the results to this CSV file")
    a = ap.parse_args(argv)

    files = []
    for p in map(Path, a.inputs):
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXT) if p.is_dir() else [p]
    if not files:
        sys.exit("no images found")
    rec = Recognizer(a.weights, device=a.device, seeds=a.seeds, lexicon_path=a.lexicon_file if a.lexicon else None)
    if a.lexicon and rec.lexicon is None:
        sys.exit(f"word list not found: {a.lexicon_file} (see lexicon/README.md for how to build it)")
    pen = float("inf") if a.strict else a.penalty
    rows = []
    for i in range(0, len(files), a.batch):
        chunk = files[i:i + a.batch]
        imgs, ok = [], []
        for f in chunk:
            im = read_image(f)
            if im is None:
                print(f"{f}\t[cannot read image]")
                continue
            imgs.append(im)
            ok.append(f)
        if not imgs:
            continue
        for f, r in zip(ok, rec.recognize(imgs, use_lexicon=a.lexicon, penalty=pen)):
            p = r["candidates"][0]["prob"] if r["candidates"] else ""
            print(f"{f}\t{r['text']}")
            rows.append([str(f), r["text"], p])
    if a.csv:
        with open(a.csv, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "prediction", "candidate_probability"])
            w.writerows(rows)
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
