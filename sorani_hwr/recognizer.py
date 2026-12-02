"""Word recognition with one or more trained ConvNeXt CRNN-CTC models.

Decoding follows the evaluation code of the Sorani-HWord experiments:
  * greedy CTC decoding of every model;
  * with several models (ensemble), the candidate strings are the models' greedy outputs and each
    candidate is scored by the sum of its CTC log-likelihoods under all models;
  * with a word list, the lexicon words within edit distance 4 of the greedy strings are added as
    candidates; strings that are not in the word list lose `penalty` (in log-likelihood units).
    penalty = inf means that only words from the list can be returned.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import ConvNeXtCRNN
from .preprocess import H, MINW, preprocess
from .text import normalize, to_standard

try:
    from rapidfuzz import process as _rf_process
    from rapidfuzz.distance import Levenshtein as _rf_lev
except ImportError:                                    # optional dependency
    _rf_process = _rf_lev = None


def _levenshtein(a, b):
    if _rf_lev is not None:
        return _rf_lev.distance(a, b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Lexicon:
    """Word list (UTF-8, one word per line; anything after the first space is ignored)."""

    def __init__(self, words, charset):
        cs = set(charset)
        ws = (normalize(w) for w in words)
        self.words = sorted({w for w in ws if w and all(c in cs for c in w)})
        self._set = set(self.words)

    @classmethod
    def from_file(cls, path, charset):
        with open(path, encoding="utf-8-sig") as f:
            return cls((ln.split()[0] for ln in f if ln.strip()), charset)

    def __contains__(self, w):
        return w in self._set

    def __len__(self):
        return len(self.words)

    def neighbours(self, s, limit=30, max_dist=4):
        if not s:
            return []
        if _rf_process is not None:
            return [r[0] for r in _rf_process.extract(s, self.words, scorer=_rf_lev.distance,
                                                      limit=limit, score_cutoff=max_dist)]
        d = sorted((_levenshtein(s, w), w) for w in self.words)
        return [w for k, w in d if k <= max_dist][:limit]


class Recognizer:
    def __init__(self, weights_dir, device=None, seeds=None, lexicon_path=None):
        self.weights_dir = Path(weights_dir)
        cfg = json.loads((self.weights_dir / "config.json").read_text(encoding="utf-8"))
        self.config = cfg
        self.charset = cfg["charset"]
        self.itos = {i + 1: c for i, c in enumerate(self.charset)}
        self.vocab = {c: i + 1 for i, c in enumerate(self.charset)}
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.models = {}
        for m in cfg["models"]:
            if seeds and m["seed"] not in seeds:
                continue
            net = ConvNeXtCRNN(len(self.charset) + 1, cfg.get("height", H))
            sd = torch.load(self.weights_dir / m["file"], map_location="cpu", weights_only=True)
            net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
            self.models[m["seed"]] = net.to(self.device).eval()
        if not self.models:
            raise ValueError(f"no model weights found in {self.weights_dir}")
        self.lexicon = None
        if lexicon_path and Path(lexicon_path).is_file():
            self.lexicon = Lexicon.from_file(lexicon_path, self.charset)

    # ------------------------------------------------------------------ network
    def _batch(self, imgs):
        widths = [max(im.shape[1], MINW) for im in imgs]
        W = ((max(widths) + 31) // 32) * 32
        x = torch.ones(len(imgs), 1, H, W)
        for i, im in enumerate(imgs):
            x[i, 0, :, :im.shape[1]] = (torch.from_numpy(im.astype(np.float32)) / 255.0 - 0.5) / 0.5
        lens = [(w // 4) * 2 for w in widths]
        return x, lens

    @torch.no_grad()
    def log_probs(self, net_inputs, seeds):
        """Per model: list of (T_i, C) log-probability arrays, one per image."""
        x, lens = self._batch(net_inputs)
        x = x.to(self.device)
        out = {}
        for s in seeds:
            with torch.autocast("cuda", enabled=self.device.type == "cuda"):
                o = self.models[s](x)
            lp = o.float().log_softmax(2).cpu().numpy()
            out[s] = [lp[b, :lens[b]] for b in range(len(net_inputs))]
        return out

    def greedy(self, lp):
        s, prev = [], 0
        for k in lp.argmax(1):
            k = int(k)
            if k != prev and k != 0:
                s.append(self.itos[k])
            prev = k
        return "".join(s)[::-1]                        # labels were reversed for left-to-right CTC

    def ctc_loglik(self, lp, words):
        T, C = lp.shape
        inp = torch.from_numpy(np.ascontiguousarray(lp, dtype=np.float32)).unsqueeze(1).expand(T, len(words), C)
        tg = [[self.vocab[c] for c in w[::-1]] for w in words]
        tl = torch.tensor([len(t) for t in tg], dtype=torch.long)
        tgt = torch.tensor([v for t in tg for v in t], dtype=torch.long)
        il = torch.full((len(words),), T, dtype=torch.long)
        nll = F.ctc_loss(inp.contiguous(), tgt, il, tl, blank=0, reduction="none", zero_infinity=False)
        return (-torch.nan_to_num(nll, nan=1e4, posinf=1e4)).numpy()

    # ------------------------------------------------------------------ public API
    def recognize(self, images, seeds=None, use_lexicon=False, penalty=20.0, topk=5):
        """images: list of image arrays (any size, gray or colour).

        Returns one dict per image: text (standard spelling), raw (internal spelling), candidates,
        per-model greedy strings, the network input image and timing.
        """
        seeds = [s for s in (seeds or sorted(self.models)) if s in self.models] or sorted(self.models)
        t0 = time.perf_counter()
        inputs = [preprocess(im) for im in images]
        lps = self.log_probs(inputs, seeds)
        lex = self.lexicon if use_lexicon else None
        results = []
        for i, net_in in enumerate(inputs):
            greedy = {s: self.greedy(lps[s][i]) for s in seeds}
            cands = [g for g in greedy.values() if g]
            if lex is not None:
                for g in list(dict.fromkeys(cands)):
                    cands += lex.neighbours(g)
            words = list(dict.fromkeys(cands))
            scored = []
            if words:
                ll = sum(self.ctc_loglik(lps[s][i], words) for s in seeds)     # summed, as in the evaluation
                for w, l in zip(words, ll):
                    in_lex = lex is not None and w in lex
                    sc = float(l) if (lex is None or in_lex) else float(l) - penalty
                    scored.append((sc, w, float(l), in_lex))
                scored.sort(key=lambda t: -t[0])
            finite = [t for t in scored if math.isfinite(t[0])]
            if finite:
                m = max(t[0] for t in finite)
                z = sum(math.exp(t[0] - m) for t in finite)
                cand_out = [dict(text=to_standard(w), raw=w, loglik=round(l, 3), in_lexicon=inl,
                                 prob=round(math.exp(sc - m) / z, 4)) for sc, w, l, inl in finite[:topk]]
                best = finite[0][1]
            else:
                cand_out, best = [], next(iter(greedy.values()), "")
            results.append(dict(text=to_standard(best), raw=best, candidates=cand_out,
                                greedy={str(s): to_standard(g) for s, g in greedy.items()},
                                net_input=net_in))
        dt = (time.perf_counter() - t0) * 1000
        for r in results:
            r["ms_per_image"] = round(dt / max(1, len(results)), 1)
        return results

    def info(self):
        return dict(device=str(self.device), seeds=sorted(self.models), charset=self.charset,
                    lexicon_words=len(self.lexicon) if self.lexicon else 0,
                    model=self.config.get("model", ""), results=self.config.get("results", {}))
