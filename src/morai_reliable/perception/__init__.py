"""Transport-independent detector outputs; no ROS or model-runtime dependency."""

from .contract import (BOX_ORDER, CLASSES, from_bevfusion, read_jsonl,
                       timestamp, validate_packet, write_jsonl)

__all__ = ['BOX_ORDER', 'CLASSES', 'from_bevfusion', 'read_jsonl',
           'timestamp', 'validate_packet', 'write_jsonl']
