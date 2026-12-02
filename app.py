"""Web application: recognise handwritten Sorani words in the browser.

  python app.py                 # http://127.0.0.1:7860
  python app.py --port 8000 --device cpu
The server runs locally; uploaded images are processed in memory and never stored.
"""
import argparse
import base64
import os
from pathlib import Path

import cv2
from flask import Flask, jsonify, request, send_from_directory

from sorani_hwr import Recognizer, __version__
from sorani_hwr.preprocess import decode_image_bytes

ROOT = Path(__file__).resolve().parent
MAX_FILES = 64

app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0          # always serve the current page files
REC = None


def png_data_url(img):
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/info")
def info():
    d = REC.info()
    d["version"] = __version__
    return jsonify(d)


@app.route("/api/recognize", methods=["POST"])
def recognize():
    files = request.files.getlist("images")[:MAX_FILES]
    if not files:
        return jsonify(error="no images received"), 400
    mode = request.form.get("models", "ensemble")
    seeds = None if mode == "ensemble" else [int(mode)]
    lex = request.form.get("lexicon", "off")
    try:
        penalty = float(request.form.get("penalty", 20))
    except ValueError:
        penalty = 20.0
    use_lex = lex in ("prefer", "strict") and REC.lexicon is not None
    pen = float("inf") if lex == "strict" else penalty

    imgs, names, out = [], [], []
    for f in files:
        im = decode_image_bytes(f.read())
        if im is None:
            out.append(dict(name=f.filename, error="cannot read this file as an image"))
            continue
        imgs.append(im)
        names.append(f.filename)
    if imgs:
        for name, r in zip(names, REC.recognize(imgs, seeds=seeds, use_lexicon=use_lex, penalty=pen)):
            out.append(dict(name=name, text=r["text"], candidates=r["candidates"], greedy=r["greedy"],
                            ms=r["ms_per_image"], net_input=png_data_url(r["net_input"])))
    return jsonify(results=out, lexicon_used=use_lex)


EXAMPLES = None
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@app.route("/api/examples")
def examples():
    if EXAMPLES is None:
        return jsonify(examples=[])
    names = sorted(p.name for p in EXAMPLES.iterdir() if p.suffix.lower() in IMG_EXT)[:24]
    return jsonify(examples=names)


@app.route("/examples/<path:name>")
def example_file(name):
    if EXAMPLES is None:
        return jsonify(error="no examples folder"), 404
    return send_from_directory(str(EXAMPLES), name)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="upload too large (limit 64 MB per request)"), 413


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--weights", default=str(ROOT / "weights"))
    ap.add_argument("--lexicon", default=str(ROOT / "lexicon" / "sorani_hword_words.txt"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--examples", default=str(ROOT / "examples"),
                    help="folder of example word images shown on the page (default: examples/ if it exists)")
    ap.add_argument("--open", action="store_true", help="open the page in the default web browser")
    a = ap.parse_args()
    global REC, EXAMPLES
    if a.examples and Path(a.examples).is_dir():
        EXAMPLES = Path(a.examples).resolve()
    print("loading the models ...")
    REC = Recognizer(a.weights, device=a.device, lexicon_path=a.lexicon)
    i = REC.info()
    url = f"http://{a.host}:{a.port}"
    print(f"models {i['seeds']} on {i['device']} | word list: {i['lexicon_words']:,} words")
    print(f"\n  Sorani-HWord Recognizer is running at {url}\n  Close this window (or press Ctrl+C) to stop it.\n")
    if a.open:
        import threading
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host=a.host, port=a.port, debug=False, threaded=False)


if __name__ == "__main__":
    main()
