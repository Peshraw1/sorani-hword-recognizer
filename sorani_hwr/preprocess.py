"""Image preprocessing, identical to the pipeline used to train the model.

1. colour -> grayscale by the per-pixel minimum of the channels (as in the Sorani-HWord grayscale images),
2. tight crop to the ink (Otsu threshold, 3x3 opening, 12 px margin),
3. resize to height 96 with the aspect ratio kept, width capped at 320 px.
"""
import cv2
import numpy as np

H = 96
MAXW = 320
MINW = 96


def to_gray(img):
    """Accepts a gray, BGR, BGRA (OpenCV) or RGB(A) array; returns uint8 grayscale."""
    img = np.asarray(img)
    if img.dtype == np.uint16:
        img = (img / 257.0).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        g = img
    else:
        if img.shape[2] == 4:                     # composite transparent pixels on white
            a = img[:, :, 3:4].astype(np.float32) / 255.0
            img = (img[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a))
        g = img[:, :, :3].min(axis=2)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if g.mean() < 110:                            # light writing on a dark background
        g = 255 - g
    return g


def crop_and_resize(gray, height=H, maxw=MAXW):
    img = gray
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.where(bw > 0)
    if len(xs) > 20:
        p = 12
        y0, y1 = max(ys.min() - p, 0), min(ys.max() + p, img.shape[0])
        x0, x1 = max(xs.min() - p, 0), min(xs.max() + p, img.shape[1])
        img = img[y0:y1, x0:x1]
    h, w = img.shape
    nw = min(max(16, int(round(w * height / h))), maxw)
    return cv2.resize(img, (nw, height), interpolation=cv2.INTER_AREA)


def preprocess(img):
    """Any image array -> (96, w) uint8 network input, w <= 320."""
    return crop_and_resize(to_gray(img))


def decode_image_bytes(data):
    """Decodes an uploaded file (PNG, JPEG, BMP, TIFF, ...) keeping alpha; returns an array or None."""
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)


def read_image(path):
    """Reads an image from disk (works with non-ASCII paths on Windows)."""
    return decode_image_bytes(np.fromfile(str(path), dtype=np.uint8).tobytes())
