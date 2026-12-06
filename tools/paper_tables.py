#!/usr/bin/env python3
"""Regenerate every table of the paper from the benchmark log, in one command (#224).

    .venv/bin/python tools/paper_tables.py [--latex] [--check PAPER.tex]

Verifies the log's chain, then builds each table from the entries its
caption cites (microinfer.paper_tables) and prints it, row by row, in plain
text, or with --latex as the paper's own cells. Two tables, the survival
experiment's and the prefill reaction's, also read the files their runs
logged by hash, from --files: each is checked against the log before it is
read.

With --check, compares every table with the paper's and exits 1 on any
cell that differs, naming it. Writes nothing, appends nothing, and needs no
GPU, no model weights and no git.

In the review copy (tools/anonymise.py), a few entries have identifying
text redacted; they are named in redacted.json beside the log, and their own
hashes are excused, their links still checked.

The package's import loads the CUDA extension and reaches the driver. What
this tool reads is pure Python, so where that fails, on a machine without a
GPU or without the extension built, it loads those modules alone.
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))


def _without_the_extension() -> None:
    """Import microinfer; failing that, stand in for the package with one
    that runs nothing at import, so that its pure-Python modules load alone."""
    try:
        importlib.import_module("microinfer")
    except (ImportError, RuntimeError):
        package = types.ModuleType("microinfer")
        package.__path__ = [str(REPO / "src" / "microinfer")]
        sys.modules["microinfer"] = package


_without_the_extension()
from microinfer import benchlog, paper_tables  # noqa: E402

FILES = REPO / paper_tables.RUN_FILES
PAPER = REPO / "docs" / "ICML_2027" / "paper_ICML.tex"

_PLAIN = [(r"\$<\$", "<"), (r"\\,", " "), (r"\{,\}", ","), (r"\\%", "%"), (r"\\_", "_"),
          (r"--", "-")]
_POWER = re.compile(r"\$(\d+) \\times 10\^\{(-?\d+)\}\$")


def plain(text: str) -> str:
    """A LaTeX cell as plain text: 21{,}504 -> 21,504, $2 \\times 10^{-5}$ -> 2e-5."""
    text = _POWER.sub(lambda m: f"{m.group(1)}e{m.group(2)}", text)
    for pattern, replacement in _PLAIN:
        text = re.sub(pattern, replacement, text)
    return text


def show(key: paper_tables.Key, rows: paper_tables.Rows, latex: bool) -> None:
    label, index = key
    describe = re.split(r"\.\s", paper_tables.TABLES[key].__doc__)[0]
    print(f"\n{label}" + (f" ({index + 1})" if index else "") + f": {' '.join(describe.split())}")
    for row in rows:
        print(" & ".join(row) + " \\\\" if latex else " | ".join(plain(c) for c in row))


def differences(made: dict, paper: dict) -> list[str]:
    """Each cell that differs, as `label row: ours != the paper's`."""
    out = []
    for key, rows in made.items():
        theirs = paper.get(key)
        if theirs is None:
            out.append(f"{key[0]}: the paper has no such table")
            continue
        for i in range(max(len(rows), len(theirs))):
            ours = rows[i] if i < len(rows) else None
            row = theirs[i] if i < len(theirs) else None
            if ours != row:
                out.append(f"{key[0]} row {i + 1}: {ours} != {row}")
    out += [f"{k[0]}: not regenerated" for k in paper if k not in made]
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", type=Path, default=benchlog.DEFAULT_LOG)
    parser.add_argument("--files", type=Path, default=FILES,
                        help="the folder of the survival runs' logged files")
    parser.add_argument("--latex", action="store_true", help="print the paper's own cells")
    parser.add_argument("--check", type=Path, nargs="?", const=PAPER, default=None,
                        help="compare with the paper's tables (default: the repository's)")
    args = parser.parse_args(argv)
    if args.check is not None and not args.check.exists():
        parser.error(f"no paper at {args.check}; give its path to --check")

    count = benchlog.verify(args.log, redacted=benchlog.redacted_entries(args.log))
    log = paper_tables.load(args.log, args.files)
    made = paper_tables.regenerate(log)
    print(f"{count} entries, their chain verified; {len(made)} tables")
    for key, rows in made.items():
        show(key, rows, args.latex)

    if args.check is not None:
        found = differences(made, paper_tables.paper(args.check.read_text()))
        print()
        if found:
            print("\n".join(found))
            return 1
        print(f"every table matches {args.check.name}, cell for cell")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
