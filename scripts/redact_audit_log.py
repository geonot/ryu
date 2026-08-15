#!/usr/bin/env python3
"""Redact secrets from an existing .ryu/audit.log in place.

Write-time redaction (ryu_ai/redact.py) only protects entries written from now
on. Logs recorded before it landed still hold plaintext credentials — this
repo's own log contained a live GitHub PAT in 12 places. Run this once per
machine to clean history.

    python scripts/redact_audit_log.py [path/to/audit.log] [--dry-run]

Writes to a temp file and atomically replaces the original, so an interrupted
run cannot truncate the log. The original is kept as <name>.prerecact.bak only
on request, because a backup of a file whose whole problem is that it contains
secrets is usually not what you want.

IMPORTANT: redaction is not credential rotation. Any secret that appeared here
should be treated as disclosed and rotated at the provider.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ryu_ai.redact import has_secret, redact, redact_obj  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="?", default=".ryu/audit.log")
    ap.add_argument("--dry-run", action="store_true", help="report, change nothing")
    ap.add_argument("--keep-backup", action="store_true",
                    help="keep the unredacted original as <name>.preredact.bak")
    args = ap.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"no such file: {path}")
        return 1

    total = changed = malformed = 0
    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".audit-redact-")
    try:
        with open(tmp_fd, "w") as out, open(path, errors="replace") as src:
            for line in src:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                total += 1
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    # Never drop data we cannot parse; redact it as raw text.
                    malformed += 1
                    safe = redact(line)
                    changed += safe != line
                    out.write(safe + "\n")
                    continue
                redacted = redact_obj(entry)
                if redacted != entry:
                    changed += 1
                out.write(json.dumps(redacted) + "\n")

        if args.dry_run:
            os.unlink(tmp_name)
            print(f"[dry-run] {path}: {total} entries, {changed} would be redacted"
                  f"{f', {malformed} malformed' if malformed else ''}")
            return 0

        if args.keep_backup:
            path.replace(path.with_suffix(".log.preredact.bak"))
        os.replace(tmp_name, path)
        os.chmod(path, 0o600)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    print(f"{path}: {total} entries, {changed} redacted"
          f"{f', {malformed} malformed' if malformed else ''}")
    leftover = has_secret(path.read_text(errors="replace"))
    print("verification:", "FAILED — secrets remain" if leftover else "clean")
    if changed:
        print("\nNOTE: redaction is not rotation. Treat any credential that "
              "appeared in this log as disclosed and rotate it.")
    return 1 if leftover else 0


if __name__ == "__main__":
    raise SystemExit(main())
