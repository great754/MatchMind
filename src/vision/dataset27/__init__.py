"""M27 human-label dataset assembly; no model fitting or serving integration."""

from .audit import assemble, audit, split_manifest

__all__ = ['assemble', 'audit', 'split_manifest']
