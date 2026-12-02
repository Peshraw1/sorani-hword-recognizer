"""Sorani-HWord Recognizer: offline recognition of handwritten Central Kurdish (Sorani) words."""
from .preprocess import preprocess, read_image
from .recognizer import Lexicon, Recognizer
from .text import normalize, to_standard

__version__ = "1.0.0"
__all__ = ["Recognizer", "Lexicon", "preprocess", "read_image", "normalize", "to_standard", "__version__"]
