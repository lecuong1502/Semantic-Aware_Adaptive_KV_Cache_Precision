"""The anonymised review copy for double-blind review (#224).

The identity check is the point: a term is found whatever its case, accents
or separators, only as a whole word, in a file, a path or a .gz; it is
redacted in text and in the log, the log's chain still verifying around the
entries redacted; and a copy with a term left, or a README with a URL or
an issue number, is refused. The build is run on a small repository made
here, with made-up names.
"""

import gzip
import json
import subprocess
from pathlib import Path

import pytest
from conftest import load_tool

from microinfer import benchlog

anonymise = load_tool("anonymise")

NAME = "Trần Thị Mỹ Hạnh"
REDACTED = f"experiments/logs/{benchlog.REDACTED}"
TERMS = anonymise.usable([NAME, "Example Institute of Technology", "mhanh42", "Ann"])
FIRST, SECOND = "a1b2c3d4" + "0" * 32, "a1b2c3d5" + "1" * 32
COMMITS = {FIRST: "commit-0001", SECOND: "commit-0002"}
SCRUB = anonymise.Scrubber(TERMS, COMMITS)


def test_a_term_is_folded_from_case_accents_and_separators():
    assert anonymise.fold("Trần Thị-Mỹ_Hạnh") == "tran thi my hanh"
    assert anonymise.fold("ĐẠI HỌC") == "dai hoc"
    assert "ann" not in TERMS, "a term under four characters would match ordinary words"
    assert TERMS[0] == "example institute of technology", "longest first"


def test_a_term_matches_as_a_whole_word_only():
    matcher = anonymise.pattern(TERMS)
    for text in ("By TRAN THI MY HANH.", "tran-thi_my.hanh", "user mhanh42 wrote"):
        assert matcher.search(anonymise.fold(text)), text
    for text in ("xtran thi my hanh", "mhanh421", "my hanh"):
        assert not matcher.search(anonymise.fold(text)), text


def test_redaction_replaces_the_original_spelling_whatever_it_was():
    text = f"Author: {NAME}, of the EXAMPLE institute-of-technology; tran thi my hanh too."
    redacted, count = anonymise.redact(text, TERMS)
    assert count == 3
    assert redacted == "Author: [redacted], of the [redacted]; [redacted] too."
    assert anonymise.redact("nothing here", TERMS) == ("nothing here", 0)


def test_the_log_is_redacted_in_place_and_its_chain_still_verifies(tmp_path):
    log, out = tmp_path / "log.jsonl", tmp_path / "out.jsonl"
    for results in ({"i": 0}, {"process": "/home/mhanh42/repo/.venv/bin/python",
                               "attributed": {"/home/mhanh42/x": 1}}, {"by": NAME}):
        benchlog.append("test", model=None, context_length=None, precision_tiers=None,
                        results=results, log=log)
    rows = benchlog.read(log)
    assert "\\u" in log.read_text().splitlines()[2], "the log escapes the accents"
    changed, count = anonymise.redact_log(log, out, anonymise.Scrubber(TERMS))
    assert changed == [rows[1]["sha256"], rows[2]["sha256"]] and count == 3
    original, redacted = log.read_text().splitlines(), out.read_text().splitlines()
    assert redacted[0] == original[0]
    assert json.loads(redacted[2])["results"] == {"by": "[redacted]"}
    entry = json.loads(redacted[1])
    assert entry["results"] == {"process": "/home/[redacted]/repo/.venv/bin/python",
                                "attributed": {"/home/[redacted]/x": 1}}
    assert (entry["sha256"], entry["previous"]) == (rows[1]["sha256"], rows[1]["previous"])
    with pytest.raises(benchlog.LogTampered, match="entry 2"):
        benchlog.verify(out)
    assert benchlog.verify(out, redacted=set(changed)) == 3


def test_two_keys_that_redaction_would_merge_are_refused():
    with pytest.raises(ValueError, match="lost"):
        anonymise._strings({"/home/mhanh42/x": 1, "/home/Mhanh42/x": 2}, SCRUB.scrub)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "src" / "a.py").write_text(f'"""Written by {NAME}."""\nx = 1\n')
    (repo / "src" / "b.py").write_text("y = 2\n")
    (repo / "LICENSE").write_text("Apache License\n")
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "x"\nlicense = { file = "LICENSE" }\nversion = "0"\n')
    (repo / "docs" / "thesis.tex").write_text(f"{NAME}\n")
    (repo / "README.md").write_text("by mhanh42, https://example.com, #12\n")
    log = repo / anonymise.LOG
    log.parent.mkdir(parents=True)
    benchlog.append("test", model=None, context_length=None, precision_tiers=None,
                    results={"who": "mhanh42"}, log=log)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    return repo


def test_the_review_copy_holds_the_code_and_log_redacted_and_an_anonymous_readme(tmp_path):
    repo = _repo(tmp_path)
    out = tmp_path / "review"
    report = anonymise.build(out, anonymise.Scrubber(TERMS), repo=repo, runs=[])
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "README.md", anonymise.LOG, REDACTED, "pyproject.toml", "src/a.py", "src/b.py"]
    # ICML: "author names and licenses should be removed" from the code.
    assert (out / "pyproject.toml").read_text() == '[project]\nname = "x"\nversion = "0"\n'
    assert (out / "src" / "a.py").read_text() == '"""Written by [redacted]."""\nx = 1\n'
    assert report == {"files": {"src/a.py": 1}, "log_entries": 1, "log_replaced": 1}
    assert benchlog.verify(out / anonymise.LOG,
                           redacted=benchlog.redacted_entries(out / anonymise.LOG)) == 1
    assert anonymise.check(out, anonymise.Scrubber(TERMS)) == []
    with pytest.raises(SystemExit, match="exists"):
        anonymise.build(out, anonymise.Scrubber(TERMS), repo=repo, runs=[])


def test_a_term_left_anywhere_or_a_link_in_the_readme_is_refused(tmp_path):
    out = tmp_path / "review"
    (out / "data").mkdir(parents=True)
    (out / "README.md").write_text("See https://example.com and issue #12.\n")
    (out / "data" / "mhanh42-notes.txt").write_text("fine\n")
    with gzip.open(out / "data" / "trace.csv.gz", "wt") as f:
        f.write("t,free\n# recorded by Tran Thi My Hanh\n")
    (out / "data" / "log.jsonl").write_text(json.dumps({"by": NAME, "at": FIRST[:8]}) + "\n")
    assert anonymise.check(out, SCRUB) == [
        "data/log.jsonl:1: 'tran thi my hanh'",
        "data/log.jsonl:1: commit 'a1b2c3d4'",
        "data/mhanh42-notes.txt: its path names a term",
        "data/trace.csv.gz:2: 'tran thi my hanh'",
        "README.md: a URL, 'https://'",
        "README.md: an issue number, '#12'",
    ]


def test_the_terms_come_from_git_the_machine_and_the_ignored_terms_file(tmp_path):
    repo = _repo(tmp_path)
    subprocess.run(["git", "config", "user.name", "Mỹ Hạnh"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "mhanh42@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "remote", "add", "origin",
                    "https://github.com/mhanh42/Some-Project_Name.git"], cwd=repo, check=True)
    (repo / anonymise.TERMS_FILE).write_text(f"# the cover\n{NAME}\n\n")
    terms = anonymise.found_terms(repo)
    for term in ("Mỹ Hạnh", "mhanh42@example.com", "mhanh42", "Some-Project_Name", NAME):
        assert term in terms
    assert "# the cover" not in terms and "" not in terms


def test_the_shipped_readme_names_no_one_and_links_nowhere():
    assert not anonymise._URL.search(anonymise.README)
    assert not anonymise._ISSUE.search(anonymise.README)
    assert "tools/paper_tables.py" in anonymise.README


PAPER_TEX = r"""% Written by Tran Thi My Hanh, see github.com/mhanh42
\begin{icmlauthorlist}
  \icmlauthor{Tran Thi My Hanh}{inst}
\end{icmlauthorlist}
\icmlaffiliation{inst}{Example Institute of Technology}
\icmlcorrespondingauthor{Tran Thi My Hanh}{mhanh42@example.com}
The engine gives 50\% more.
\ificmlshowauthors
\section*{Acknowledgements}
We thank Tran Thi My Hanh.
\fi
"""


def test_the_paper_is_checked_as_the_submission_prints_it():
    """Comments, the author block and the acknowledgements are not printed in
    a submission; a term, a code host or an issue number anywhere else is."""
    assert anonymise.check_paper(PAPER_TEX, TERMS) == []
    printed = PAPER_TEX.replace(
        "The engine gives 50\\% more.",
        "As in mhanh42's thesis.\nCode at https://github.com/x/y, see \\#12 and #34.")
    assert anonymise.check_paper(printed, TERMS) == [
        "paper line 7: 'mhanh42'", "paper line 8: 'github.com'", "paper line 8: '\\#12'",
        "paper line 8: '#34'"]


def test_the_repository_s_paper_prints_nothing_that_names_its_authors():
    terms = anonymise.usable(anonymise.found_terms())
    paper = (anonymise.REPO / anonymise.PAPER).read_text(encoding="utf-8")
    assert anonymise.check_paper(paper, terms) == []


def test_a_commit_id_whole_or_abbreviated_becomes_its_pseudonym():
    """Only an id that names one commit is replaced; a hex run that names
    none, or two, or is longer than a commit id, is left alone."""
    text = (f"at {FIRST}, then {SECOND[:9]}; ambiguous a1b2c3d, unknown deadbeef0, "
            f"an entry {'a1b2c3d4' * 8}")
    scrubbed, count = SCRUB.scrub(text)
    assert scrubbed == ("at commit-0001, then commit-0002; ambiguous a1b2c3d, unknown "
                        f"deadbeef0, an entry {'a1b2c3d4' * 8}")
    assert count == 2


def test_the_log_s_commits_become_pseudonyms_and_its_chain_still_verifies(tmp_path):
    log, out = tmp_path / "log.jsonl", tmp_path / "out.jsonl"
    for results in ({"i": 0}, {"commits": [FIRST[:8], SECOND]}):
        benchlog.append("test", model=None, context_length=None, precision_tiers=None,
                        results=results, log=log)
    rows = benchlog.read(log)
    changed, count = anonymise.redact_log(log, out, SCRUB)
    assert changed == [rows[1]["sha256"]] and count == 2
    assert benchlog.read(out)[1]["results"] == {"commits": ["commit-0001", "commit-0002"]}
    assert benchlog.verify(out, redacted=set(changed)) == 2


def test_the_pseudonyms_number_the_repository_s_commits_from_the_first(tmp_path):
    repo = _repo(tmp_path)
    for message in ("one", "two"):
        subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-q",
                        "--allow-empty", "-m", message], cwd=repo, check=True)
    names = anonymise.commit_names(repo)
    first = subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=repo,
                           capture_output=True, text=True).stdout.strip()
    assert len(names) == 2 and names[first] == "commit-0001"


def test_the_paper_naming_a_commit_is_refused():
    assert anonymise.check_paper(f"Run at {FIRST[:8]}.", [], COMMITS) == [
        "paper line 1: commit 'a1b2c3d4'"]
