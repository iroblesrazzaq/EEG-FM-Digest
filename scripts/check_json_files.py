#!/usr/bin/env python3
"""Exit non-zero if any given file is not valid JSON (no args: exit 0)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def invalid_json_files(paths: list[str]) -> list[str]:
    bad: list[str] = []
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            continue
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            bad.append(raw)
    return bad


def main(argv: list[str]) -> int:
    bad = invalid_json_files(argv)
    for path in bad:
        print(f"invalid JSON: {path}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
