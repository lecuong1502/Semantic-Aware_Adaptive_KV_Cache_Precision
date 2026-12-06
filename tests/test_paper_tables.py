"""The paper's tables, regenerated from the benchmark log (#224).

The decisive test is the last: every table of the paper, built from the
repository's log, equals the paper's own, cell for cell. The rest pin the
pieces it rests on: how the paper's rows are read, how numbers are rounded
and ranges written, and that a run's file is read only if it is the one the
log names.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import load_tool

from microinfer import benchlog, paper_tables

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "docs" / "ICML_2027" / "paper_ICML.tex"
FILES = REPO / "data" / "survival"

TEX = r"""
\begin{table}[t]
\caption{One.}
\label{tab:one}
\begin{tabular}{lr}
\toprule
Name & Value \\
\midrule
A & 21{,}504 \\
B & 0.21\,s \\
\midrule
C & $2 \times 10^{-5}$ \\
\bottomrule
\end{tabular}
\caption{Two.}
\label{tab:two}
\begin{tabular}{lr}
\toprule
X & 1 \\
\bottomrule
\end{tabular}
\begin{tabular}{lr}
Y & 2 \\
\end{tabular}
\end{table}
"""


def test_the_paper_s_rows_are_read_below_the_header_and_keyed_by_label():
    """Rows above a tabular's first \\midrule are its header; a later \\midrule
    only separates. A tabular belongs to the label before it, and a second
    one under a label is its index 1."""
    tables = paper_tables.paper(TEX)
    assert tables == {
        ("tab:one", 0): [["A", "21{,}504"], ["B", "0.21\\,s"], ["C", "$2 \\times 10^{-5}$"]],
        ("tab:two", 0): [["X", "1"]],
        ("tab:two", 1): [["Y", "2"]],
    }


def test_numbers_are_rounded_half_up_and_ranges_collapse_when_equal():
    assert paper_tables.half_up(2.625, 2) == "2.63"
    assert paper_tables.half_up(86.25, 1) == "86.3"
    assert paper_tables.half_up(196.5) == "197"
    assert paper_tables.spread([12.56, 13.28], 1) == "12.6--13.3"
    assert paper_tables.spread(iter([16.0, 16.0]), 2) == "16.00"
    assert paper_tables.thousands(85596) == "85{,}596"


def test_a_kl_keeps_two_figures_and_a_tiny_one_is_a_power_of_ten():
    assert paper_tables.kl(0) == "0"
    assert paper_tables.kl(0.0363) == "0.036"
    assert paper_tables.kl(0.19033) == "0.19"
    assert paper_tables.kl(2.09e-5) == "$2 \\times 10^{-5}$"
    assert paper_tables.kl(7.9e-6) == "$8 \\times 10^{-6}$"


def test_a_run_s_file_is_read_only_if_it_is_the_one_the_log_names(tmp_path):
    (tmp_path / "run.events.jsonl").write_text('{"taken_bytes": 1, "applied_ns": 5}\n')
    digest = hashlib.sha256((tmp_path / "run.events.jsonl").read_bytes()).hexdigest()
    entry = {"sha256": "ab" * 32, "config": {"files": {"run.events.jsonl": digest}}}
    log = paper_tables.Log([entry], tmp_path)
    assert paper_tables._take_ns(log, entry) == 5
    (tmp_path / "run.events.jsonl").write_text('{"taken_bytes": 1, "applied_ns": 6}\n')
    with pytest.raises(ValueError, match="not the logged"):
        paper_tables._take_ns(log, entry)
    with pytest.raises(FileNotFoundError, match="no folder"):
        paper_tables._take_ns(paper_tables.Log([entry]), entry)


def test_an_entry_is_found_by_a_prefix_that_names_one_and_only_one():
    log = paper_tables.Log([{"sha256": "abc1" + "0" * 60}, {"sha256": "abc2" + "0" * 60}])
    assert log.entry("abc1")["sha256"].startswith("abc1")
    with pytest.raises(KeyError, match="2 entries"):
        log.entry("abc")


def test_the_tool_names_each_cell_that_differs():
    tool = load_tool("paper_tables")
    made = {("tab:a", 0): [["x", "1"], ["y", "2"]]}
    paper = {("tab:a", 0): [["x", "1"], ["y", "3"]], ("tab:b", 0): [["z"]]}
    assert tool.differences(made, paper) == [
        "tab:a row 2: ['y', '2'] != ['y', '3']", "tab:b: not regenerated"]
    assert tool.plain("21{,}504 at 0.21\\,s, $2 \\times 10^{-5}$, 54\\%, 26.5--27.8K") == (
        "21,504 at 0.21 s, 2e-5, 54%, 26.5-27.8K")


def test_the_redacted_entries_are_read_from_beside_the_log(tmp_path):
    log = tmp_path / "benchmark.jsonl"
    assert benchlog.redacted_entries(log) == set()
    benchlog.write_redacted(log, ["ab", "cd"])
    assert benchlog.redacted_entries(log) == {"ab", "cd"}


def test_the_tiers_effective_bits_are_read_from_the_log():
    bits = paper_tables.tier_bits(paper_tables.load(benchlog.DEFAULT_LOG), paper_tables.QWEN)
    assert bits == {"FP16": 16.0, "INT8": 8.625, "INT4": 4.625, "INT2": 2.625}


@pytest.mark.skipif(not FILES.is_dir() or not PAPER.exists(),
                    reason="the survival runs' files, or the paper, are not here")
def test_the_tool_needs_no_gpu_and_no_built_extension():
    """With the extension unimportable, as on a reviewer's machine, the tool
    still checks every table, and never loads it."""
    script = (
        "import sys, importlib.util\n"
        "sys.modules['microinfer._microinfer'] = None\n"
        f"spec = importlib.util.spec_from_file_location('t', {str(REPO / 'tools' / 'paper_tables.py')!r})\n"
        "tool = importlib.util.module_from_spec(spec); spec.loader.exec_module(tool)\n"
        "code = tool.main(['--check'])\n"
        "assert sys.modules['microinfer._microinfer'] is None\n"
        "sys.exit(code)\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "every table matches" in done.stdout


@pytest.mark.skipif(not FILES.is_dir() or not PAPER.exists(),
                    reason="the survival runs' files, or the paper, are not here")
def test_every_table_of_the_paper_is_regenerated_from_the_log_cell_for_cell():
    benchlog.verify(benchlog.DEFAULT_LOG)
    log = paper_tables.load(benchlog.DEFAULT_LOG, FILES)
    paper = paper_tables.paper(PAPER.read_text())
    made = paper_tables.regenerate(log)
    assert sorted(made) == sorted(paper), "a table of the paper is not regenerated"
    for key, rows in made.items():
        assert rows == paper[key], key
