"""Template-driven MRP acquisition and immutable native-label export.

No ROS or learning libraries are imported by this package's offline helpers.
"""

from .generation import generate_campaign
from .capture import capture_campaign, audit_capture
from .export import export_frames
from .calibration import convert_sensor_config

__all__ = ["generate_campaign", "capture_campaign", "audit_capture", "export_frames", "convert_sensor_config"]
