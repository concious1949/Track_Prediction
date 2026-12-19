"""Backward-compatible imports for the original optical-flow tracker.

The shared interface and model adapters live in ``track_prediction.trackers``.
This module keeps the names that earlier code and documentation may import.
"""

from typing import TYPE_CHECKING, Protocol

from .motion import Observation
from .trackers.base import LostTrack
from .trackers.optical_flow import OpticalFlowTracker

if TYPE_CHECKING:
    from .video import Frame


class VehicleTracker(Protocol):
    def update(self, frame: "Frame") -> Observation:
        """Estimate the road contact point for the selected vehicle."""
        ...


__all__ = ["LostTrack", "OpticalFlowTracker", "VehicleTracker"]
