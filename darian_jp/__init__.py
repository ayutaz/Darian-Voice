"""Japanese extension for Darian.

The package keeps every Japanese-specific step (text normalization, G2P, accent
features, dataset preparation and the training pipeline) outside the original
``darian`` package. The acoustic models, the vocoder and the binary format are
shared with the English voices.
"""

__version__ = "0.1.0"
