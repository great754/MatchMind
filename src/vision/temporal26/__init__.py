"""M26 experimental soccer temporal ball research.

This package is deliberately isolated from serving and canonical artifacts.
It accepts only explicit visual candidates and keeps observed, predicted and
offline-interpolated locations distinct.
"""

from .sampling import context_indices, temporal_stack
from .tracking import BallTrack, TrackPoint

__all__ = ['context_indices', 'temporal_stack', 'BallTrack', 'TrackPoint']
