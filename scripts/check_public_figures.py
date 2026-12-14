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
from collections.abc import Iterator

CODE = (".py", ".sh", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".dockerfile")
DOCS = (".md", ".rst", ".txt")
_N = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_PCT = r"\b\d+(?:\.\d+)?\s?%"
_DAYS = r"\bover\s+(?:the\s+(?:last|past)\s+)?(?:\d+\s+and\s+)?\d+\s+days\b"
_GAP = r"(?:[^.;]|\.\d){0,60}"  # same sentence: a "." ends it unless it is a decimal point
RULES = [
    ("card count listed or idle", re.compile(r"\b\d+\b[^.;:#]{0,40}\b(?:(?:were|was)\s+listed|sat\s+idle)\b", re.I)),
    ("cards renters held", re.compile(r"\brenters?\s+(?:held|rented|rent)\s+(?:at\s+most\s+|only\s+)?\d", re.I)),
    ("utilisation over a period", re.compile(rf"{_PCT}{_GAP}{_DAYS}|{_DAYS}{_GAP}{_PCT}", re.I)),
    ("one provider's node count", re.compile(_N + r"\b[^.;#]{0,30}\bnodes?\s+of\s+(?:one|a|the|that|this)\s+provider\b", re.I)),
    ("demand percentile", re.compile(r"\bp(?:50|75|90|95|99)\s*=\s*\d", re.I)),
]


def text_of(path: str, line: str) -> str:
    """The public prose on a line: the comment of a code line, the whole line of a doc."""
    if path.lower().endswith(DOCS):
        return line.lstrip(">")
    if path.lower().endswith(CODE) or path.rsplit("/", 1)[-1] == "Dockerfile":
        i = line.find("#")
        return line[i:].lstrip("#") if i >= 0 else ""
    return ""


def blocks(path: str, lines: list[str]) -> Iterator[tuple[int, str]]:
    """Runs of consecutive prose lines as one text, so a figure wrapped onto the next line still matches."""
    start, parts = 0, []
    for no, line in enumerate([*lines, ""], 1):
        text = text_of(path, line).strip()
        if text:
            start = start or no
            parts.append(text)
        elif parts:
            yield start, " ".join(parts)
            start, parts = 0, []


def findings(path: str, lines: list[str]) -> Iterator[str]:
    for no, text in blocks(path, lines):
        for name, rx in RULES:
            if rx.search(text):
                yield f"{path}:{no}: {name}: {text[:160]}"
                break


def _selftest() -> None:
    # Made-up figures; the "#" is added at run time so this file passes its own scan.
    bad = [["23 single cards were listed"], ["19 sat idle"], ["renters held at most 9 single"],
           ["utilisation 77% over 9 days"], ["over 4 and 40 days: 71% and 82%"],
           ["the seven 8-card nodes of one provider"], ["(p95 = 27)"],
           ["with 91%", "utilisation over 9 days"], ["23 single cards were", "listed"]]
    ok = [["GPU utilization at limit (>= 5%) - should fail"], ["10 single-GPU machines"],
          ["utilization.gpu 0-1%, utilization.memory 6-13%"], ["B300 is pinned at 6.40"],
          ["idle pay follows renter demand"], ["share 23%", "", "over 9 days"],
          ["Alert at 80% disk usage.", "Keep logs over 9 days."], ["if 2 GPUs are idle, skip"],
          ["skip when 3 nodes are listed"]]
    for block in bad:
        assert list(findings("a.py", ["# " + t for t in block])), block
    for block in ok:
        assert not list(findings("a.py", ["# " + t if t else "x = 1" for t in block])), block
    assert not list(findings("a.json", ["23 cards were listed"]))
    assert list(findings("README.md", ["23 cards were listed"]))
    assert list(findings("README.md", ["> 23 cards were", "> listed"]))


def main(argv: list[str]) -> int:
    _selftest()
    paths = argv or subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    out = []
    for path in paths:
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
