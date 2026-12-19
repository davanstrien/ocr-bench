"""Evaluate OCR outputs in private workspaces with ground truth, rules or VLM judges.

v0.1 is CLI-first: the stable contract is the ``ocr-bench`` CLI, exit codes, JSON envelope
and workspace/board schemas. Internal Python modules are not a frozen library API.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ocr-bench")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0"
