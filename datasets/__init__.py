"""Recorded data: download, convert once, and read. Files are kept in data/ and not in git."""

from datasets.spoken_digits import SpokenDigits, load_spoken_digits

__all__ = ["SpokenDigits", "load_spoken_digits"]
