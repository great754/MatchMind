"""M29 dataset gatekeeping for the existing M26 detector.

This package deliberately decides whether a real M29 experiment is safe to
start.  It does not define, replace, or train a detector.
"""

from .audit import audit

__all__ = ["audit"]
