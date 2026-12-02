"""Character and word error rate of the app on labelled images.

Either a CSV with the columns path,label:
  python tools/evaluate.py --csv my_test.csv
or the Test A set of the Sorani-HWord experiments (unseen writers, needs the split file of training):
  python tools/evaluate.py --root ".../images_grayscale" --split split.json --set A
Options: --seeds 1 (single model), --lexicon, --strict, --limit N.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sorani_hwr.preprocess import read_image  # noqa: E402
from sorani_hwr.recognizer import Recognizer, _levenshtein  # noqa: E402
from sorani_hwr.text import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load_items(a):
    if a.csv:
        with open(a.csv, encoding="utf-8-sig", newline="") as f:
            return [(r["path"], r["label"]) for r in csv.DictReader(f)]
    root = Path(a.root)
    sp = json.loads(Path(a.split).read_text(encoding="utf-8"))
    unseen = {normalize(w) for w in sp["unseen_words"]}
    forms = set(sp["test_writers"] if a.set in ("A", "B") else sp["train_writers"] + sp["val_writers"] + sp["test_writers"])
    items = []
    with open(root / "manifest.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            lab = normalize(r["ground_truth"])
            if r["form_id"] not in forms:
                continue
            if (a.set == "A" and lab in unseen) or (a.set in ("B", "B2") and lab not in unseen):
                continue
            p = root / r["form_id"] / Path(r["grayscale_path"].replace("\\", "/")).name
            if p.is_file():
                items.append((str(p), lab))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--root")
    ap.add_argument("--split")
    ap.add_argument("--set", default="A", choices=["A", "B", "B2"])
    ap.add_argument("--weights", default=str(ROOT / "weights"))
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--lexicon", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--penalty", type=float, default=20.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    items = load_items(a)
    if a.limit:
        items = items[:a.limit]
    rec = Recognizer(a.weights, device=a.device, seeds=a.seeds,
                     lexicon_path=ROOT / "lexicon" / "sorani_hword_words.txt" if a.lexicon else None)
    pen = float("inf") if a.strict else a.penalty
    ce = cn = we = 0
    for i in range(0, len(items), a.batch):
        chunk = items[i:i + a.batch]
        res = rec.recognize([read_image(p) for p, _ in chunk], use_lexicon=a.lexicon, penalty=pen)
        for (_, ref), r in zip(chunk, res):
            ref = normalize(ref)
            d = _levenshtein(r["raw"], ref)
            ce += d
            cn += len(ref)
            we += d > 0
        print(f"\r{min(i + a.batch, len(items))}/{len(items)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    n = len(items)
    print(f"images {n} | models {sorted(rec.models)} | lexicon {a.lexicon} strict {a.strict} | "
          f"CER {100 * ce / max(1, cn):.2f}% | WER {100 * we / max(1, n):.2f}%")


if __name__ == "__main__":
    main()
