# Sorani-HWord Recognizer

Offline recognition of handwritten **Central Kurdish (Sorani)** words, in the browser or from the command line.
It runs a ConvNeXt-Tiny CRNN-CTC network trained on the [Sorani-HWord dataset](https://doi.org/10.17632/dmpvgbtbs4.1)
(46,347 word images from 951 writers). You give it an image of one handwritten word, and it returns the word as
Unicode text.

![Main page of the web application](docs/main_page.png)

![Result cards](docs/results.png)

## Features

- **Web page:** drop or choose word images (up to 64 at a time), or draw a word with the mouse.
  For each image the page shows the result, the five best candidates and the image as the network sees it.
  You can download the results as a CSV file.
- **Command line:** recognise files or whole folders and write a CSV file.
- **Python API:** `Recognizer(...).recognize([...])`.
- **Models:** an ensemble of three models trained with different seeds (most accurate), or a single model (faster).
- **Optional word list:** prefer, or force, words from a word list, for example the 9,034 words of the dataset
  (see [lexicon/README.md](lexicon/README.md); the list is not included in the repository).
- **Runs locally:** no internet connection is needed. Images are processed in memory and never stored.
  The app uses a CUDA GPU when available and runs on a CPU otherwise.

## Accuracy

The numbers below are character and word error rates (CER and WER) on test sets of Sorani-HWord. The test sets use
writers that are not in the training data. Each of the three models was trained with a different seed.

| Setting | CER | WER |
|---|---|---|
| Single model, Test-I (unseen writers), mean ± sd of 3 seeds | 9.00 ± 0.20% | 38.20 ± 0.62% |
| Single model, Test B2 (words not seen in training) | 8.64 ± 0.41% | 37.59 ± 1.59% |
| Ensemble of the 3 models, Test A (unseen writers) | 8.05% | 33.92% |
| Ensemble + word list "only words from the list", Test A | 2.88% | 7.34% |

The word list contains the test words, so the last row is an upper bound: it holds only when the words to be read
are in the list. `tools/evaluate.py` reproduces the Test A rows with the app's own code (see below).

## Quick start

You need Python 3.9 or newer ([python.org](https://www.python.org) or Anaconda).

**Windows:**

1. Download the repository: green **Code** button → **Download ZIP**, then unzip it.
2. Double-click **`Start_App.bat`**.

**Linux or macOS:** run `sh start_app.sh` in the unzipped folder.

The launcher does the rest:

- it finds Python (a project `.venv`, Anaconda/Miniconda, or `python` on the PATH);
- if packages are missing, it offers to install them into a private `.venv` folder (about 1 GB, first start only);
- it downloads the trained weights from the [Releases](../../releases) page if they are missing, and checks their
  SHA-256 sums;
- it opens http://127.0.0.1:7860 in your browser.

Close the black window to stop the app.

## Manual installation

```bash
git clone https://github.com/Peshraw1/sorani-hword-recognizer.git
cd sorani-hword-recognizer
pip install -r requirements.txt
python tools/download_weights.py
```

The weights are three files (`convnext_seed1.pt` to `convnext_seed3.pt`, about 65 MB each) that go in `weights/`,
next to `weights/config.json`. One file is enough for single-model use. In that case, remove the other entries from
`weights/config.json`.

## Usage

### Web application

```bash
python app.py --open
```

Options:

| Option | Meaning |
|---|---|
| `--open` | Open the page in the browser |
| `--port 8000` | Use another port |
| `--device cpu` | Force the CPU |
| `--examples FOLDER` | Show a strip of clickable example images (default: `examples/` if present) |

### Command line

```bash
python -m sorani_hwr.cli word.png
python -m sorani_hwr.cli my_images/ --csv results.csv
python -m sorani_hwr.cli my_images/ --lexicon            # prefer words from the word list
python -m sorani_hwr.cli my_images/ --lexicon --strict   # only words from the word list
python -m sorani_hwr.cli word.png --seeds 1              # single model
```

### Python

```python
from sorani_hwr import Recognizer, read_image

rec = Recognizer("weights", lexicon_path="lexicon/sorani_hword_words.txt")
res = rec.recognize([read_image("word.png")], use_lexicon=True)
print(res[0]["text"], res[0]["candidates"][:3])
```

## Input images

The model works best on images that look like the training data:

- one word per image;
- dark ink on light paper, scanned or photographed flat;
- little background around the word.

Colour images are converted with the per-pixel minimum of the colour channels, so blue, red or green ink appears
dark, as in the dataset. The word is cropped automatically to its ink and scaled to a height of 96 pixels, with the
width capped at 320 pixels. Text lines, whole pages and printed text are outside the scope of the model. Drawings
made with a mouse are read less reliably than pen writing.

## How it works

1. **Preprocessing** (`sorani_hwr/preprocess.py`): the image is converted to gray, tightly cropped with an Otsu
   threshold and resized. This is the same procedure as in training.
2. **Network** (`sorani_hwr/model.py`): ConvNeXt-Tiny feature extractor (1-channel input, downsampling only in
   height after the stem) → 2-layer bidirectional LSTM → 34 outputs (33 Sorani letters + CTC blank).
   It has 32.4 million parameters.
3. **Decoding** (`sorani_hwr/recognizer.py`):
   - greedy CTC decoding of each model;
   - with the ensemble, the candidates are scored by the sum of their CTC log-likelihoods under all models;
   - with the word list, list words within 4 edits of the reading are added as candidates, and readings that are
     not in the list lose a penalty ("preference strength" on the page, `--penalty` on the command line).
4. **Output** uses standard Sorani spelling. A word-final heh is written as ە, as in version 2 of the dataset
   labels; any other heh is written as ه (U+0647).

## Reproducing the accuracy

```bash
python tools/evaluate.py --root "<Sorani-HWord>/images_grayscale" --split split.json --set A --seeds 1
python tools/evaluate.py --root "<Sorani-HWord>/images_grayscale" --split split.json --set A
python tools/evaluate.py --root "<Sorani-HWord>/images_grayscale" --split split.json --set A --lexicon --strict
```

`split.json` is the writer/word split used in training. These commands give CER/WER of 9.29/38.50 for seed 1,
8.05/33.92 for the ensemble, and 2.88/7.34 for the ensemble with the word list. `tools/export_weights.py`
converts training checkpoints into the release format. `tools/build_lexicon.py` builds the word list from the
dataset manifest.

## Tests

```bash
python -m pytest -q
```

The tests use a randomly initialised network and do not need the trained weights. One extra test runs when the
weights are installed.

## Repository layout

```
Start_App.bat          double-click launcher (Windows); start_app.sh for Linux/macOS
app.py                 web server (Flask)
static/                web page (HTML, CSS, JavaScript; no external resources)
sorani_hwr/            Python package: preprocessing, network, decoding, command line
weights/config.json    model configuration and character set (weights: see Releases)
lexicon/               place for the word list (built with tools/build_lexicon.py, see lexicon/README.md)
examples/              example word images shown on the page
tools/                 weight download and export, word-list builder, evaluation
tests/                 unit tests
```

## Citation

If you use this software, please cite it and the dataset:

> P.A. Abdalla, Sorani-HWord Recognizer: an open-source application for offline recognition of handwritten
> Central Kurdish (Sorani) words, version 1.0.0, 2026. https://github.com/Peshraw1/sorani-hword-recognizer

> B.S. Mahmood, P.A. Abdalla, G.A. Hassan, D.A. Hassan, N.H. Kak Ahmed, G.S. Salih,
> Sorani-HWord: handwritten Central Kurdish word images, Mendeley Data, 2026. https://doi.org/10.17632/dmpvgbtbs4.1

## License

The code is released under the MIT License (see `LICENSE`). The trained weights and the example images are derived
from the Sorani-HWord dataset and are subject to the dataset's licence.
