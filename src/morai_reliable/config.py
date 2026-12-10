"""Small JSON configuration loader, with explicit environment expansion."""
import json
import os
from pathlib import Path
import re


def expand(value):
    if isinstance(value, str):
        expanded = os.path.expandvars(os.path.expanduser(value))
        missing = re.findall(r'\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)', expanded)
        if missing:
            raise ValueError('Set environment variable(s): ' + ', '.join(a or b for a, b in missing))
        return expanded
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand(item) for item in value]
    return value


def load_config(path):
    path = Path(path).resolve(strict=True)
    value = expand(json.loads(path.read_text(encoding='utf-8')))
    if not isinstance(value, dict):
        raise ValueError('Configuration must be a JSON object')
    return value
