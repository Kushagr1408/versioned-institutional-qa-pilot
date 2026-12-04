#!/usr/bin/env python3
"""manifest_tool.py - SHA-256 manifest for this repository (standard library only).

  python manifest_tool.py verify    # check every line of MANIFEST.txt against the files on disk
  python manifest_tool.py write     # (re)write MANIFEST.txt for the files in this folder

Files are hashed as raw bytes (no line-ending or encoding conversion), so a file hashes the same on
Windows, Linux and macOS as long as Git does not rewrite its line endings (see .gitattributes).

The handbook text files (corpus/corpus_v0.jsonl, corpus/corpus_v1.jsonl) are copyrighted and are NOT
distributed. Their hashes stay in MANIFEST.txt so that anyone who rebuilds them from the official PDFs can
check whether they obtained the same bytes. 'verify' reports them as NOT DISTRIBUTED, not as errors.
"""
import hashlib
import os
import re
import sys
from datetime import datetime

NOT_DISTRIBUTED = {"corpus/corpus_v0.jsonl", "corpus/corpus_v1.jsonl"}
SKIP_DIRS = {".git", "__pycache__"}
SKIP_FILES = {"MANIFEST.txt"}
LINE = re.compile(r"^([0-9A-Fa-f]{64})\s+(.+?)\s*$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest().upper()


def read_manifest(path="MANIFEST.txt"):
    entries = {}
    with open(path, encoding="utf-8-sig") as f:
        for raw in f:
            m = LINE.match(raw.strip())
            if m:
                entries[m.group(2).replace("\\", "/")] = m.group(1).upper()
    return entries


def list_files(root="."):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            rel = os.path.relpath(os.path.join(dirpath, name), root).replace("\\", "/")
            if rel in SKIP_FILES:
                continue
            found.append(rel)
    return sorted(found)


def verify():
    entries = read_manifest()
    ok = bad = missing = skipped = 0
    for rel in sorted(entries):
        if not os.path.exists(rel):
            if rel in NOT_DISTRIBUTED:
                skipped += 1
                print(f"NOT DISTRIBUTED  {rel}")
            else:
                missing += 1
                print(f"MISSING          {rel}")
            continue
        if sha256(rel) == entries[rel]:
            ok += 1
            print(f"OK               {rel}")
        else:
            bad += 1
            print(f"MISMATCH         {rel}")
    extra = [f for f in list_files() if f not in entries]
    for rel in extra:
        print(f"NOT IN MANIFEST  {rel}")
    print(f"\nOK={ok}  MISMATCH={bad}  MISSING={missing}  NOT DISTRIBUTED={skipped}  NOT IN MANIFEST={len(extra)}")
    if bad or missing:
        print("RESULT: PROBLEM - do not publish until every MISMATCH/MISSING line is explained.")
        return 1
    print("RESULT: all listed files are present and unchanged." + (" Run 'write' to add the NOT IN MANIFEST files." if extra else ""))
    return 0


def write():
    old = read_manifest() if os.path.exists("MANIFEST.txt") else {}
    lines = []
    for rel in list_files():
        lines.append((rel, sha256(rel)))
    present = {rel for rel, _ in lines}
    for rel in sorted(NOT_DISTRIBUTED):
        if rel not in present and rel in old:
            lines.append((rel, old[rel]))  # carry the hash over, the file itself is not shipped
    lines.sort(key=lambda x: x[0].lower())
    with open("MANIFEST.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("SHA-256 Reproducibility Manifest (Final Pilot Package)\n")
        f.write(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write("=" * 80 + "\n")
        for rel, digest in lines:
            f.write(f"{digest}  {rel}\n")
    print(f"MANIFEST.txt written: {len(lines)} entries ({len(NOT_DISTRIBUTED & {r for r, _ in lines} - present)} carried over, not distributed).")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        sys.exit(verify())
    if cmd == "write":
        sys.exit(write())
    sys.exit(__doc__)
