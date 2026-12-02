"""Tests that run without the trained weights (random network), plus one test with the weights if present.

  python -m pytest -q
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from sorani_hwr.model import ConvNeXtCRNN
from sorani_hwr.preprocess import H, MAXW, preprocess, to_gray
from sorani_hwr.recognizer import Lexicon, Recognizer, _levenshtein
from sorani_hwr.text import normalize, to_standard

ROOT = Path(__file__).resolve().parent.parent
CHARSET = list("ئابتجحخدرزسشعغفقلمنوپچڕژڤکگڵھۆیێە")


def synthetic_word(w=600, h=300):
    img = np.full((h, w), 255, np.uint8)
    img[120:180, 100:500] = 30           # a dark bar standing in for ink
    return img


def test_preprocess_shape_and_crop():
    out = preprocess(synthetic_word())
    assert out.shape[0] == H and 16 <= out.shape[1] <= MAXW and out.dtype == np.uint8
    assert out.min() < 100 and out.max() > 200


def test_colour_uses_channel_minimum_and_alpha():
    rgb = np.full((20, 20, 3), 255, np.uint8)
    rgb[5:10, 5:10] = (255, 255, 40)      # one channel dark (coloured ink) -> minimum is 40
    g = to_gray(rgb)
    assert g[7, 7] == 40 and g[0, 0] == 255
    rgba = np.zeros((10, 10, 4), np.uint8)  # fully transparent -> white
    assert to_gray(rgba).min() == 255


def test_text_normalisation():
    assert normalize("كتێب ي") == "کتێبی"
    assert normalize("هەولێر") == "ھەولێر"
    assert to_standard(normalize("هەولێر")) == "هەولێر"
    assert to_standard(normalize("جوانکیله")) == "جوانکیلە"       # word-final heh is the vowel ە


def test_levenshtein():
    assert _levenshtein("کتێب", "کتێبی") == 1
    assert _levenshtein("", "ab") == 2


def test_lexicon_filters_and_neighbours():
    lx = Lexicon(["کتێب", "کتێبخانە", "abc", "کتێب"], CHARSET)
    assert len(lx) == 2 and "کتێب" in lx
    assert lx.neighbours("کتێبی")[0] == "کتێب"


def test_model_output_shape():
    net = ConvNeXtCRNN(len(CHARSET) + 1).eval()
    with torch.no_grad():
        o = net(torch.zeros(2, 1, H, 128))
    assert o.shape == (2, 64, len(CHARSET) + 1)


@pytest.fixture
def random_weights(tmp_path):
    torch.manual_seed(0)
    net = ConvNeXtCRNN(len(CHARSET) + 1)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, tmp_path / "m.pt")
    (tmp_path / "config.json").write_text(json.dumps(dict(charset=CHARSET, models=[dict(seed=1, file="m.pt")])),
                                          encoding="utf-8")
    return tmp_path


def test_recognizer_pipeline_random_weights(random_weights, tmp_path):
    lex = tmp_path / "words.txt"
    lex.write_text("کتێب\nهەولێر\n", encoding="utf-8")
    rec = Recognizer(random_weights, device="cpu", lexicon_path=lex)
    res = rec.recognize([synthetic_word(), synthetic_word(300, 200)], use_lexicon=True, penalty=math.inf)
    assert len(res) == 2
    for r in res:
        assert set(r) >= {"text", "candidates", "greedy", "net_input"}
        assert all(c["in_lexicon"] for c in r["candidates"])


WEIGHTS = ROOT / "weights" / "config.json"


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="trained weights not installed")
def test_trained_weights_load():
    rec = Recognizer(ROOT / "weights", device="cpu", seeds=[1])
    r = rec.recognize([synthetic_word()])[0]
    assert isinstance(r["text"], str)
