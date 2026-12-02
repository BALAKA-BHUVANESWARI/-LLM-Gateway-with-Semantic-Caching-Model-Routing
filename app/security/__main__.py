"""Command line helpers:

    python -m app.security audit-verify [PATH]     check the audit file's hash chain (default: $AUDIT_LOG_PATH)
    python -m app.security generate-key            print a random value for GATEWAY_ADMIN_KEY / GATEWAY_KEY_PEPPER
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .audit import discover_files, verify_files
from .credentials import generate_secret


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    if cmd == "generate-key":
        print(generate_secret(32))
        return 0
    if cmd == "audit-verify":
        raw = argv[1] if len(argv) > 1 else os.environ.get("AUDIT_LOG_PATH", "")
        if not raw:
            print("usage: python -m app.security audit-verify PATH   (or set AUDIT_LOG_PATH)", file=sys.stderr)
            return 2
        files = discover_files(Path(raw))
        if not files:
            print(f"no audit file found at {raw}", file=sys.stderr)
            return 2
        report = verify_files(files)
        print(f"files checked : {', '.join(str(f) for f in files)}")
        print(f"records       : {report.records}")
        if not report.ok:
            print(f"RESULT        : TAMPERED OR CORRUPT - {report.error} ({report.file}, line {report.line})")
            return 1
        print("RESULT        : chain intact")
        print(f"head hash     : {report.head}")
        print("Keep the head hash somewhere else (a ticket, a chat message): removing records from the END of the log is only")
        print("detectable by comparing against a head hash you saved earlier.")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
