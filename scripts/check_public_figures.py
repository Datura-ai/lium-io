#!/usr/bin/env python3
"""Fail when a source comment or doc line in this public repository states business figures.

This repository is public: a comment or README line is published the moment it merges and stays in
history. Demand data (how many cards were listed, sat idle or were rented, utilisation over a period,
a demand percentile, one provider's node count) belongs on the private ticket; a comment carries the
setting and a general reason ("follows renter demand"). Prices and caps are public settings and are not
matched. Scans every tracked file: the comment part of code lines, and whole lines of Markdown.
Usage: python3 scripts/check_public_figures.py [FILE ...]   (no files: every tracked file)
"""
import re
import subprocess
import sys

CODE = (".py", ".sh", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".dockerfile")
DOCS = (".md", ".rst", ".txt")
_N = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
RULES = [
    ("card count listed or idle", re.compile(r"\b\d+\b[^.;:#]{0,40}\b(?:were|was|are|sat)\s+(?:listed|idle)\b", re.I)),
    ("cards renters held", re.compile(r"\brenters?\s+(?:held|rented|rent)\s+(?:at\s+most\s+|only\s+)?\d", re.I)),
    ("utilisation over a period", re.compile(
        r"(?=.*\b\d+(?:\.\d+)?\s?%)(?=.*\bover\s+(?:the\s+(?:last|past)\s+)?(?:\d+\s+and\s+)?\d+\s+days\b)", re.I)),
    ("one provider's node count", re.compile(_N + r"\b[^.;#]{0,30}\bnodes?\s+of\s+(?:one|a|the|that|this)\s+provider\b", re.I)),
    ("demand percentile", re.compile(r"\bp(?:50|75|90|95|99)\s*=\s*\d", re.I)),
]


def text_of(path, line):
    """The public prose on a line: the comment of a code line, the whole line of a doc."""
    if path.lower().endswith(DOCS):
        return line
    if path.lower().endswith(CODE) or path.rsplit("/", 1)[-1] == "Dockerfile":
        i = line.find("#")
        return line[i:] if i >= 0 else ""
    return ""


def findings(path, lines):
    for no, line in enumerate(lines, 1):
        text = text_of(path, line)
        for name, rx in RULES:
            if text and rx.search(text):
                yield f"{path}:{no}: {name}: {line.strip()[:160]}"
                break


def _selftest():
    bad = ["# 11 single cards were listed", "# 12 sat idle", "# renters held at most 6 single",
           "# utilisation 31% over 7 days", "# over 7 and 30 days: 38% and 58%",
           "# the five 8-card nodes of one provider", "# (p95 = 5)"]
    ok = ["# GPU utilization at limit (>= 5%) - should fail", "x = 1  # 10 single-GPU machines",
          "# utilization.gpu 0-1%, utilization.memory 6-13%", "# B300 is pinned at 6.40",
          "# idle pay follows renter demand"]
    for line in bad:
        assert list(findings("a.py", [line])), line
    for line in ok:
        assert not list(findings("a.py", [line])), line
    assert not list(findings("a.json", ["# 11 cards were listed"]))
    assert list(findings("README.md", ["11 cards were listed"]))


def main(argv):
    _selftest()
    paths = argv or subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    out = []
    for path in paths:
        if path == "scripts/check_public_figures.py":
            continue  # its own rules and self-test examples
        try:
            with open(path, encoding="utf-8") as f:
                out += findings(path, f.read().splitlines())
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue
    for line in out:
        print(line)
    if out:
        print(f"{len(out)} line(s) state business figures in public text; keep them on the private ticket and "
              "write the setting with a general reason instead.", file=sys.stderr)
    return 1 if out else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
