#!/usr/bin/env python3
"""Build the anonymised review copy for double-blind review, and check it (#224).

    .venv/bin/python tools/anonymise.py OUT [--term TEXT ...] [--zip]

The repository is public under its owner's account and names its work, so
reviewers get a copy instead, uploaded by the owner to an anonymising
host. This builds it in OUT, a new folder:

- the code (src/, tools/, tests/, studies/, the build files), as tracked;
- the benchmark log, experiments/logs/benchmark.jsonl;
- the survival runs' files that two of the paper's tables read beside the
  log (microinfer.paper_tables), byte for byte, at data/survival/;
- a README with no names, URLs or issue numbers, saying how to regenerate
  every table in one command (tools/paper_tables.py).

Identifying text is then redacted, and the result checked. The terms are the
git author's name and email, the GitHub remote's owner and repository, the
home folder's user, the project's title (the repository's name), the lines
of .anonymity-terms at the repository's root, which git ignores (for the
owner's full name, university and the like), and any --term. A term is
matched without regard to case, accents, or which of space, hyphen,
underscore or dot separates its words, and only as a whole word.

The paper is checked first, as the submission prints it, without its
comments, author block and acknowledgements: for a term, a link to a code
host, or an issue number. Any of them stops the build.

Every occurrence in a text file is replaced with [redacted], and listed. In
the log, an entry's strings are redacted in place, keeping its recorded
hashes; the entries changed are named in experiments/logs/redacted.json, so
that benchlog.verify excuses their own hashes and checks everything else.
A run's file is never changed, since its hash is in the log: one holding a
term stops the build. Finally every file of OUT, its path, and what a .gz
holds, is searched for every term; the build fails, naming each, if any is
left. The README is also checked for URLs and issue numbers.

The log's git commits are kept: they are how its entries name their code.
"""

from __future__ import annotations

import argparse
import getpass
import gzip
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from collections.abc import Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from microinfer import benchlog, paper_tables  # noqa: E402

#: What the review copy takes from the tracked files: these folders and files.
INCLUDE = ("src/", "tools/", "tests/", "studies/", "CMakeLists.txt", "pyproject.toml",
           "requirements.txt", "LICENSE", "experiments/logs/benchmark.jsonl")
LOG = "experiments/logs/benchmark.jsonl"
TERMS_FILE = ".anonymity-terms"
MARK = "[redacted]"
#: Shorter terms would match ordinary words.
SHORTEST = 4
SEPARATORS = r"[\s\-_.]+"

README = """\
# MicroInfer: adaptive KV cache precision under video memory contention

This is the code and the measurement record behind the submitted paper, for
review. It is a copy: the authors' names, and the text that would name
them, are removed.

## What is here

- `src/microinfer/` and `src/core_kernels/`: the inference engine, written for
  this work: CUDA kernels for every layer, the paged cache with its precision
  tiers, the pressure monitor, the importance scorer and the precision
  controller. Dense projections call cuBLAS.
- `tools/`: the scripts that ran every experiment and summarised it.
- `tests/`: the test suite. Many tests need an NVIDIA GPU, the model weights
  or the git history, none of which is part of this copy, and skip or fail
  without them.
- `experiments/logs/benchmark.jsonl`: the benchmark log, one JSON entry per
  measurement, each with the code version, GPU, driver and what else held the
  GPU at the time. Entries are hash-chained: each holds the SHA-256 of its own
  content and of the entry before it. The paper names entries by the start of
  their hash.
- `experiments/logs/redacted.json`: the few entries whose identifying text
  (a local path, a name in a prompt) was replaced with `[redacted]`. Their own
  hashes no longer hold; their place in the chain still does.
- `data/survival/`: the recorder traces and engine timelines of the survival
  experiment's runs, which the log names by SHA-256.

## Regenerate every table of the paper

No GPU, model weights or network are needed: Python 3.10 or later with numpy.

    python -m venv .venv && .venv/bin/pip install numpy
    .venv/bin/python tools/paper_tables.py

This verifies the log's chain, then builds each table from the entries its
caption cites and prints it row by row. `--latex` prints the cells as the
paper typesets them.

## Build the engine

Needs CUDA 12 or later, CMake 3.24 or later and a C++17 compiler:

    .venv/bin/pip install -e '.[test]'

The experiments themselves need an NVIDIA GPU with at least 6 GiB and the
models' weights; each tool's docstring gives its command.
"""

_URL = re.compile(r"https?://|www\.", re.I)
_ISSUE = re.compile(r"(?<![\w&])#\d+")


# --------------------------------------------------------------------------
# Terms


def fold(text: str) -> str:
    """Case, accents and separators folded away: 'Trần Thị-Mỹ_Hạnh' -> 'tran thi my hanh'."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c)).replace("đ", "d")
    return re.sub(SEPARATORS, " ", text).strip()


def _git(*args: str, cwd: Path = REPO) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def found_terms(repo: Path = REPO) -> list[str]:
    """What names the work's authors, from git, the machine and the repository."""
    terms = [_git("config", "user.name", cwd=repo), _git("config", "user.email", cwd=repo)]
    email = terms[1]
    if "@" in email:
        terms.append(email.split("@")[0])
    remote = _git("remote", "get-url", "origin", cwd=repo)
    match = re.search(r"[:/]([^/:]+)/([^/]+?)(?:\.git)?$", remote)
    if match:
        terms += [match.group(1), match.group(2)]
    terms += [repo.name, Path.home().name, getpass.getuser()]
    path = repo / TERMS_FILE
    if path.exists():
        terms += [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.startswith("#")]
    return terms


def usable(terms: Iterable[str]) -> list[str]:
    """The terms folded, without repeats or ones too short to match safely,
    longest first so that a longer term is redacted whole."""
    folded = {fold(t) for t in terms if t}
    return sorted((t for t in folded if len(t) >= SHORTEST), key=lambda t: (-len(t), t))


def pattern(terms: list[str]) -> re.Pattern:
    """Matches any term in folded text, as whole words."""
    alternatives = "|".join(re.escape(t).replace(r"\ ", " +") for t in terms)
    return re.compile(rf"(?<![a-z0-9])(?:{alternatives})(?![a-z0-9])")


# --------------------------------------------------------------------------
# Redaction


def redact(text: str, terms: list[str]) -> tuple[str, int]:
    """`text` with every term replaced by MARK, and how many were.

    Matched on a folded copy whose characters map back to the original, so
    that 'Hạnh', 'HANH' and 'hanh' all go."""
    if not pattern(terms).search(fold(text)):
        return text, 0
    folded, origin = [], []
    for i, c in enumerate(text):
        f = fold(c) if not re.fullmatch(SEPARATORS, c) else " "
        f = f or ("" if unicodedata.combining(c) else c.casefold())
        for ch in f:
            folded.append(ch)
            origin.append(i)
    flat = "".join(folded)
    spans = []
    for m in pattern(terms).finditer(flat):
        start = origin[m.start()]
        end = origin[m.end() - 1] + 1
        spans.append((start, end))
    out, last = [], 0
    for start, end in spans:
        out.append(text[last:start])
        out.append(MARK)
        last = end
    out.append(text[last:])
    return "".join(out), len(spans)


def _strings(value, terms: list[str]):
    """A JSON value with its strings, keys included, redacted; and how many."""
    if isinstance(value, str):
        return redact(value, terms)
    if isinstance(value, list):
        done = [_strings(v, terms) for v in value]
        return [v for v, _ in done], sum(n for _, n in done)
    if isinstance(value, dict):
        out, count = {}, 0
        for k, v in value.items():
            key, a = redact(k, terms)
            if key in out:
                raise ValueError(f"two keys would both be {key!r} once redacted; "
                                 "one value would be lost")
            val, b = _strings(v, terms)
            out[key] = val
            count += a + b
        return out, count
    return value, 0


def unescaped(line: str) -> str:
    """A line as its reader sees it: a JSON line with its \\u escapes written
    out, since the log stores 'Hạnh' as 'H\\u1ea1nh', which no term matches."""
    try:
        return json.dumps(json.loads(line), ensure_ascii=False)
    except ValueError:
        return line


def redact_log(source: Path, target: Path, terms: list[str]) -> tuple[list[str], int]:
    """Copy the log, an entry with a term rewritten with its strings
    redacted and its recorded hashes kept. Returns the hashes of the entries
    changed and how many terms went."""
    changed, total = [], 0
    with open(source, encoding="utf-8") as f, open(target, "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                out.write(line)
                continue
            if not pattern(terms).search(fold(unescaped(line))):
                out.write(line)
                continue
            entry = json.loads(line)
            redacted, count = _strings(
                {k: v for k, v in entry.items() if k not in ("sha256", "previous")}, terms)
            redacted["previous"], redacted["sha256"] = entry["previous"], entry["sha256"]
            out.write(json.dumps(redacted, ensure_ascii=False) + "\n")
            changed.append(entry["sha256"])
            total += count
    return changed, total


# --------------------------------------------------------------------------
# Building and checking


def tracked(repo: Path) -> list[str]:
    files = _git("ls-files", cwd=repo).splitlines()
    return [f for f in files if any(f == i or (i.endswith("/") and f.startswith(i))
                                    for i in INCLUDE)]


def run_files(log: paper_tables.Log) -> list[tuple[dict, str]]:
    """The files of the survival runs the paper's tables read, by entry."""
    out = []
    for prefix in {*paper_tables.SURVIVAL.values(), *paper_tables.PREFILL.values()}:
        entry = log.entry(prefix)
        out += [(entry, name) for name in paper_tables.read_files(entry)]
    return sorted(out, key=lambda x: x[1])


def text_of(path: Path) -> str | None:
    """A file's text, a .gz's decompressed; None for one that is not text."""
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def check(out: Path, terms: list[str]) -> list[str]:
    """Every term left in OUT, by file and line; and a README naming a URL or
    an issue."""
    found = []
    matcher = pattern(terms)
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        rel = path.relative_to(out).as_posix()
        if matcher.search(fold(rel)):
            found.append(f"{rel}: its path names a term")
        text = text_of(path)
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            m = matcher.search(fold(unescaped(line)))
            if m:
                found.append(f"{rel}:{number}: '{m.group(0)}'")
    readme = (out / "README.md").read_text(encoding="utf-8")
    found += [f"README.md: a URL, '{m.group(0)}'" for m in _URL.finditer(readme)]
    found += [f"README.md: an issue number, '{m.group(0)}'" for m in _ISSUE.finditer(readme)]
    return found


#: The paper, whose printed text is checked as well.
PAPER = "docs/ICML_2027/paper_ICML.tex"
#: What the submission does not print: TeX comments, and what the style
#: prints only with [accepted] or [preprint], the author block and the
#: acknowledgements.
_UNPRINTED = [re.compile(p, re.S) for p in (
    r"(?<!\\)%[^\n]*",
    r"\\begin\{icmlauthorlist\}.*?\\end\{icmlauthorlist\}",
    r"\\icmlaffiliation\{[^{}]*\}\{[^{}]*\}",
    r"\\icmlcorrespondingauthor\{[^{}]*\}\{[^{}]*\}",
    r"\\ificmlshowauthors.*?\\fi\b",
)]
_PUBLIC = re.compile(r"github\.com|gitlab\.com|huggingface\.co/(?!datasets/|Qwen/|meta-llama/)"
                     r"|(?<![\w&])\\?#\d+", re.I)


def check_paper(tex: str, terms: list[str]) -> list[str]:
    """What the submission would print that names its authors: a term, a link
    to a code host, or an issue number; by line."""
    for unprinted in _UNPRINTED:
        tex = unprinted.sub(lambda m: "\n" * m.group(0).count("\n"), tex)
    found = []
    matcher = pattern(terms)
    for number, line in enumerate(tex.splitlines(), start=1):
        term = matcher.search(fold(line))
        for m in ([term] if term else []) + list(_PUBLIC.finditer(line)):
            found.append(f"paper line {number}: '{m.group(0)}'")
    return found


def build(out: Path, terms: list[str], repo: Path = REPO,
          runs: list[tuple[dict, str]] | None = None) -> dict:
    """Build the review copy in `out`, which must not exist yet, and check it.
    `runs` are the run files to copy, by default those the paper's tables
    read. Returns what was redacted; raises SystemExit naming what is left."""
    if out.exists():
        raise SystemExit(f"{out} exists; give a new folder")
    out.mkdir(parents=True)
    report: dict = {"files": {}, "log_entries": 0, "log_terms": 0}
    for rel in tracked(repo):
        source, target = repo / rel, out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel == LOG:
            changed, count = redact_log(source, target, terms)
            benchlog.write_redacted(target, changed)
            report["log_entries"], report["log_terms"] = len(changed), count
            continue
        text = text_of(source) if source.suffix != ".gz" else None
        if text is None:
            shutil.copy2(source, target)
            continue
        redacted, count = redact(text, terms)
        target.write_text(redacted, encoding="utf-8")
        if count:
            report["files"][rel] = count
    log = paper_tables.load(repo / LOG, repo / paper_tables.RUN_FILES)
    for entry, name in run_files(log) if runs is None else runs:
        target = out / paper_tables.RUN_FILES / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log.file(entry, name), target)  # checked against the log
    (out / "README.md").write_text(README, encoding="utf-8")
    left = check(out, terms)
    if left:
        raise SystemExit("identifying text is left in the review copy:\n  " + "\n  ".join(left))
    return report


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="a new folder for the review copy")
    parser.add_argument("--term", action="append", default=[],
                        help="another identifying term; may be repeated")
    parser.add_argument("--zip", action="store_true", help="also write OUT.zip")
    args = parser.parse_args(argv)
    terms = usable([*found_terms(), *args.term])
    if not (REPO / TERMS_FILE).exists():
        print(f"note: no {TERMS_FILE}; only the names git and the machine give are searched "
              "for. Put the authors' full names, emails and institution in it, one a line.")
    left = check_paper((REPO / PAPER).read_text(encoding="utf-8"), terms)
    if left:
        raise SystemExit("the paper would print identifying text:\n  " + "\n  ".join(left))
    report = build(args.out, terms)
    print(f"{len(terms)} terms searched for, none in the paper as printed, "
          f"none left in {args.out}")
    print(f"log: {report['log_entries']} entries redacted, {report['log_terms']} terms")
    for rel, count in sorted(report["files"].items()):
        print(f"redacted {count} in {rel}")
    if args.zip:
        archive = shutil.make_archive(str(args.out), "zip", args.out)
        print(f"wrote {archive}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
