#!/usr/bin/env python3
"""Audit intended Git payloads, not ignored local data or generated upstream trees.

Reports contain file/line/rule only; suspicious credential contents are never
printed. This complements check_results.py and cannot certify image privacy,
legal redistribution rights, live simulator compatibility, or driving safety.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
MAX_PUBLIC_BYTES = 10 * 1024 * 1024
MEDIA_IMAGES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
FORBIDDEN_SUFFIXES = {
    ".bag", ".active", ".pth", ".pt", ".ckpt", ".engine", ".onnx", ".plan",
    ".pkl", ".pickle", ".pcd", ".bin", ".npy", ".npz", ".h5", ".hdf5",
    ".mp4", ".mkv", ".mov", ".webm", ".avi", ".zip", ".7z", ".rar",
    ".tar", ".gz", ".bz2", ".xz", ".zst", ".tgz", ".txz", ".tbz2", ".lz4",
    ".whl", ".deb", ".rpm", ".appimage", ".safetensors", ".gguf", ".tflite",
    ".so", ".o", ".a", ".pyc", ".pyd", ".db", ".sqlite", ".sqlite3",
}
FORBIDDEN_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules",
                   "upstream", "work", "local", "data", "checkpoints", "build", "dist"}
REQUIRED = {
    "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "MANIFEST.in",
    "tools/check_distributions.py",
    "README.md", "pyproject.toml", "CITATION.cff", ".github/workflows/tests.yml",
    "docs/QUICKSTART.md", "docs/DATASET.md", "docs/BEVFUSION.md", "docs/VALIDATION.md",
    "docs/TESTING.md", "docs/DATA_AND_WEIGHTS.md", "docs/RELEASE_SCOPE.md", "docs/DISTRIBUTION.md",
    "configs/mrp.local.example.json", "configs/dataset/mrp_static.example.json",
    "configs/validation/replay.json", "configs/validation/live.example.json",
    "src/morai_reliable/cli.py", "src/morai_reliable/simulator/mrp.py",
    "src/morai_reliable/dataset/calibration.py", "src/morai_reliable/dataset/capture.py",
    "src/morai_reliable/validation/runner.py", "docker/rosbridge/Dockerfile",
    "integrations/bevfusion/Dockerfile", "integrations/bevfusion/source-lock.json",
    "integrations/bevfusion/requirements.txt", "integrations/bevfusion/prepare_upstream.py",
    "integrations/bevfusion/prepare_dataset.py", "integrations/bevfusion/configs/morai_reference.py",
    "integrations/bevfusion/THIRD_PARTY_NOTICES.md", "integrations/bevfusion/SOURCE_PROVENANCE.json",
    "integrations/bevfusion/licenses/MMDETECTION3D_APACHE_2_0.txt",
    "results/mrp_native_contract_verification.json",
}

# Generic documentation/test users are not private identities. The literal
# strings themselves do not contain a secret or point at this workstation.
GENERIC_USERS = {"user", "username", "youruser", "your-user", "your_user", "example",
                 "test", "tester", "runner", "ubuntu", "USER", "USERNAME"}
HOME_PATH = re.compile(r"/(?:home|Users)/([^/\s\"'<>`]+)(?:/|$)|[A-Za-z]:[\\/]Users[\\/]([^\\/\s\"'<>`]+)")
SECRET_PATTERNS = (
    ("private-key", re.compile(r"BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY")),
    ("github-token", re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})")),
    ("gitlab-token", re.compile(r"glpat-[A-Za-z0-9_-]{20,}")),
    ("cloud-access-key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("private-drive-link", re.compile(r"drive\.google\.com/(?:drive/folders|file/d)/[A-Za-z0-9_-]+")),
    ("private-drive-remote", re.compile(r"ajou_drive_private\s*:")),
)
ASSIGNED_SECRET = re.compile(
    r"(?i)(?:[\"']?(?:access_token|refresh_token|client_secret|api_key|password)[\"']?)\s*[:=]\s*[\"']([^\"'\n]{8,})[\"']")
PLACEHOLDER = re.compile(r"(?i:your[_ -]|example|placeholder|changeme|dummy|fake|not[-_ ]a[-_ ]real|PRIVATE_DO_NOT_EXPORT|\$\{|^<|^\*+$)")
INLINE_LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*(<[^>]+>|[^\s)]+)(?:\s+[^)]*)?\)")
REFERENCE_LINK = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(<[^>]+>|\S+)", re.MULTILINE)


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str


def public_names(root):
    raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "--cached", "--others",
                                   "--exclude-standard", "-z"])
    return sorted(set(name for name in raw.decode("utf-8").split("\0") if name))


def without_code_fences(text):
    lines = []
    fence = None
    for line in text.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            if fence is None:
                fence = marker.group(1)[0]
            elif marker.group(1)[0] == fence:
                fence = None
            lines.append("")
        else:
            lines.append("" if fence is not None else re.sub(r"`[^`]+`", "", line))
    return "\n".join(lines)


def audit(root, names, require_layout=True):
    root = Path(root).resolve()
    names = set(names)
    findings = []
    if require_layout:
        findings.extend(Finding(name, 0, "required-public-file-missing") for name in sorted(REQUIRED - names))
    for name in sorted(names):
        path = root / name
        if path.is_symlink():
            findings.append(Finding(name, 0, "symlink-not-allowed"))
            continue
        if not path.is_file():
            findings.append(Finding(name, 0, "selected-file-missing"))
            continue
        if set(Path(name).parts) & FORBIDDEN_PARTS:
            findings.append(Finding(name, 0, "generated-private-or-data-tree-in-public-payload"))
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            findings.append(Finding(name, 0, "model-data-archive-or-runtime-binary"))
        if path.stat().st_size >= MAX_PUBLIC_BYTES:
            findings.append(Finding(name, 0, "public-file-at-least-10MiB"))
        if path.suffix.lower() in MEDIA_IMAGES - {".svg"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            findings.append(Finding(name, 0, "unexpected-nontext-payload"))
            continue
        if "\0" in text:
            findings.append(Finding(name, 0, "unexpected-binary-nul"))
        for number, line in enumerate(text.splitlines(), 1):
            for match in HOME_PATH.finditer(line):
                user = match.group(1) or match.group(2)
                regex_placeholder = bool(re.search(r"[()|\[?*+{}]", user))
                if user not in GENERIC_USERS and not PLACEHOLDER.search(user) and not regex_placeholder:
                    findings.append(Finding(name, number, "private-user-absolute-path"))
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append(Finding(name, number, label))
            for match in ASSIGNED_SECRET.finditer(line):
                if not PLACEHOLDER.search(match.group(1)):
                    findings.append(Finding(name, number, "assigned-credential-value"))
        if path.suffix.lower() != ".md":
            continue
        markdown = without_code_fences(text)
        for pattern in (INLINE_LINK, REFERENCE_LINK):
            for match in pattern.finditer(markdown):
                target = match.group(1).strip("<>")
                parsed = urlsplit(target)
                if parsed.scheme or parsed.netloc or not parsed.path:
                    continue  # External URL/mailto or in-document anchor.
                relative = unquote(parsed.path)
                candidate = (path.parent / relative).resolve()
                line_number = markdown.count("\n", 0, match.start()) + 1
                try:
                    relname = str(candidate.relative_to(root))
                except ValueError:
                    findings.append(Finding(name, line_number, "markdown-link-escapes-repository"))
                    continue
                present = relname in names or (candidate.is_dir() and any(item.startswith(relname + "/") for item in names))
                if not candidate.exists() or not present:
                    findings.append(Finding(name, line_number, "broken-or-unpublished-relative-markdown-link"))
    lock = root / "integrations/bevfusion/source-lock.json"
    if require_layout and lock.is_file():
        try:
            content = json.loads(lock.read_text())
            for dependency in ("mmdetection3d", "mmcv"):
                if not re.fullmatch(r"[0-9a-f]{40}", content[dependency]["commit"]):
                    findings.append(Finding(str(lock.relative_to(root)), 0, "upstream-revision-not-pinned"))
        except (ValueError, KeyError, TypeError):
            findings.append(Finding(str(lock.relative_to(root)), 0, "invalid-source-lock"))
    return sorted(set(findings), key=lambda item: (item.path, item.line, item.rule))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        names = public_names(root)
        findings = audit(root, names)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print("Release audit could not inspect the repository: {}".format(type(error).__name__), file=sys.stderr)
        return 2
    for finding in findings:
        print("{}:{}: {}".format(finding.path, finding.line, finding.rule))
    if findings:
        print("FAIL: {} issue(s) in {} selected public files; suspicious contents were not printed.".format(len(findings), len(names)))
        return 1
    print("PASS: {} selected public files; required layout/locks, payload boundaries, private-path/credential patterns and relative Markdown targets.".format(len(names)))
    print("Not a certificate of image privacy, redistribution rights, live capture, model accuracy or driving safety.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
