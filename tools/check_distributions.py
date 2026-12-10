#!/usr/bin/env python3
"""Check that built core distributions retain the exact software notices."""

import argparse
from pathlib import Path
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NOTICES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")


def check(directory):
    wheels = sorted(directory.glob("*.whl"))
    sources = sorted(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise ValueError("Expected one wheel and one source distribution")
    with zipfile.ZipFile(wheels[0]) as archive:
        for name in NOTICES:
            matches = [item for item in archive.namelist()
                       if ".dist-info/" in item and Path(item).name == name]
            if len(matches) != 1 or archive.read(matches[0]) != (ROOT / name).read_bytes():
                raise ValueError("Missing or changed wheel notice: " + name)
        metadata = [item for item in archive.namelist() if item.endswith(".dist-info/METADATA")]
        if len(metadata) != 1 or b"License :: OSI Approved :: Apache Software License" not in archive.read(metadata[0]):
            raise ValueError("Wheel is missing Apache license metadata")
    with tarfile.open(sources[0], "r:gz") as archive:
        for name in NOTICES:
            matches = [item for item in archive.getmembers()
                       if item.isfile() and len(Path(item.name).parts) == 2
                       and Path(item.name).name == name]
            if len(matches) != 1 or archive.extractfile(matches[0]).read() != (ROOT / name).read_bytes():
                raise ValueError("Missing or changed source-distribution notice: " + name)
    print("Wheel and source distribution preserve LICENSE, NOTICE and third-party notices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
