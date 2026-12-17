"""Evaluate OCR outputs in private workspaces with ground truth, rules or VLM judges."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ocr-bench")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0"
