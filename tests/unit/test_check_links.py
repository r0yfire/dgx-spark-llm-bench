"""tools/check_links.py: every link in the repository's Markdown files that points inside the repository leads to a
file or folder that exists there, and every anchor (`#name`) to a heading or an `id` of the Markdown file it names, as
GitHub makes them. Links to other sites are counted and never fetched. Each test writes a small tree of its own, or
adds a link to a copy of the repository's tracked files."""

import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "check_links.py"


def tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def check(repo: Path, *files: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), "--repo", str(repo), *files], capture_output=True, text=True, check=False
    )


DOC = """# A page

## Results

Text.

## Quality: Cybench and Aider Polyglot

## myllmbox's vLLM kit for Qwen3.8-Flash-Next (`vllm-myllmbox`)

## Results

<a id="the-pin-table"></a>
"""


def test_links_that_lead_somewhere_pass(tmp_path: Path) -> None:
    repo = tree(
        tmp_path,
        {
            "README.md": (
                "# Top\n\n## Quick start\n\n"
                "See [the page](docs/page.md), [its results](docs/page.md#results), [quick](#quick-start),\n"
                "[the docs folder](docs/), [a tool](tools/x.py), ![a picture](docs/p.png 'title'),\n"
                "[uv](https://docs.astral.sh/uv/) and [mail](mailto:someone@example.invalid).\n"
            ),
            "docs/page.md": DOC + "\nBack to [the README](../README.md#top).\n",
            "docs/p.png": "",
            "tools/x.py": "",
        },
    )

    done = check(repo)

    assert done.returncode == 0, done.stderr
    assert done.stdout == (
        "check_links: 2 Markdown files, 7 links inside the repository, all found; 2 to other sites, not fetched\n"
    )


def test_a_link_to_a_missing_file_fails_naming_where_it_is(tmp_path: Path) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n\nSee\n[the engines](docs/engines/vllm.md).\n"})

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:4: docs/engines/vllm.md: no such file or folder" in done.stderr


def test_an_anchor_that_names_no_heading_fails(tmp_path: Path) -> None:
    repo = tree(
        tmp_path,
        {
            "README.md": "# Top\n\n[here](#nowhere) and [there](docs/page.md#quality)\n",
            "docs/page.md": DOC,
        },
    )

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:3: #nowhere: README.md has no heading or id 'nowhere'" in done.stderr
    assert "README.md:3: docs/page.md#quality: docs/page.md has no heading or id 'quality'" in done.stderr


def test_anchors_are_githubs_heading_slugs(tmp_path: Path) -> None:
    # Lower case, punctuation dropped (but - and _), each space a -; a repeated heading gets -1, -2, ...
    links = [
        "#a-page",
        "#results",
        "#results-1",
        "#quality-cybench-and-aider-polyglot",
        "#myllmboxs-vllm-kit-for-qwen38-flash-next-vllm-myllmbox",
        "#the-pin-table",
    ]
    repo = tree(tmp_path, {"docs/page.md": DOC + "".join(f"\n[x]({link})" for link in links) + "\n"})

    done = check(repo)

    assert done.returncode == 0, done.stderr


def test_a_slug_github_does_not_make_fails(tmp_path: Path) -> None:
    bad = ["#Results", "#results-2", "#quality:-cybench-and-aider-polyglot", "#myllmbox's-vllm-kit"]
    repo = tree(tmp_path, {"docs/page.md": DOC + "".join(f"\n[x]({link})" for link in bad) + "\n"})

    done = check(repo)

    assert done.returncode == 1
    assert done.stderr.count("docs/page.md has no heading or id") == len(bad)


def test_links_inside_code_are_not_links(tmp_path: Path) -> None:
    repo = tree(
        tmp_path,
        {
            "README.md": (
                "# Top\n\nInline: `[x](missing.md)` and ``[y](gone.md)``.\n\n"
                "```bash\necho '[z](absent.md)'\n```\n\n~~~\n[w](none.md)\n~~~\n"
                "\n# A heading inside no code\n"
            ),
        },
    )

    done = check(repo)

    assert done.returncode == 0, done.stderr


def test_a_heading_inside_a_code_block_is_no_anchor(tmp_path: Path) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n\n```\n# not a heading\n```\n\n[x](#not-a-heading)\n"})

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:7: #not-a-heading: README.md has no heading or id 'not-a-heading'" in done.stderr


def test_a_link_out_of_the_repository_fails_even_to_a_file_that_exists(tmp_path: Path) -> None:
    (tmp_path / "outside.md").write_text("# Out\n")
    repo = tree(tmp_path / "repo", {"README.md": "# Top\n\n[out](../outside.md) [abs](/etc/hosts)\n"})

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:3: ../outside.md: leads out of the repository" in done.stderr
    assert "README.md:3: /etc/hosts: not a relative link" in done.stderr


def test_an_anchor_on_a_file_that_is_not_markdown_fails(tmp_path: Path) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n\n[line](tools/x.py#L3)\n", "tools/x.py": "a\nb\nc\n"})

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:3: tools/x.py#L3: an anchor in a file that is not Markdown cannot be checked" in done.stderr


def test_reference_definitions_are_checked(tmp_path: Path) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n\nSee [the guide][guide].\n\n[guide]: docs/guide.md\n"})

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:5: docs/guide.md: no such file or folder" in done.stderr


def test_links_to_other_sites_are_never_fetched(tmp_path: Path) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(0.5)
        port = listener.getsockname()[1]
        repo = tree(tmp_path, {"README.md": f"# Top\n\n[local](http://127.0.0.1:{port}/README.md)\n"})

        done = check(repo)

        connected = True
        try:
            listener.accept()[0].close()
        except TimeoutError:
            connected = False
    assert done.returncode == 0, done.stderr
    assert not connected
    assert "1 to other sites, not fetched" in done.stdout


def test_by_default_every_markdown_file_but_those_in_hidden_folders_is_read(tmp_path: Path) -> None:
    repo = tree(
        tmp_path,
        {
            "README.md": "# Top\n",
            "tests/parity/README.md": "# Parity\n\n[gone](gone.md)\n",
            ".pytest_cache/README.md": "# Cache\n\n[gone](gone.md)\n",
            "docs/engines/vllm.md": "# vLLM\n\n[up](../../README.md)\n",
        },
    )

    done = check(repo)

    assert done.returncode == 1
    assert "tests/parity/README.md:3: gone.md: no such file or folder" in done.stderr
    assert ".pytest_cache" not in done.stderr


def test_only_the_files_named_are_read_when_some_are(tmp_path: Path) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n\n[ok](README.md)\n", "docs/bad.md": "[gone](gone.md)\n"})

    done = check(repo, "README.md")

    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("check_links: 1 Markdown file, 1 link inside the repository, all found")


def test_a_named_file_that_does_not_exist_is_a_usage_error(tmp_path: Path) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n"})

    done = check(repo, "CHANGELOG.md")

    assert done.returncode == 2
    assert "check_links: no such Markdown file: CHANGELOG.md" in done.stderr


# The review's failing inputs (review of Task 28, F2): links GitHub cannot follow that passed.


def test_a_file_name_must_match_in_case(tmp_path: Path) -> None:
    # GitHub's names are case-sensitive; the Mac's file system is not
    repo = tree(tmp_path, {"README.md": "# Top\n\n[case](docs/Results.md#agent-loop)\n", "docs/results.md": DOC})

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:3: docs/Results.md#agent-loop: no such file or folder (the case of a name differs)" in done.stderr


def test_a_link_whose_text_wraps_to_the_next_line_is_checked(tmp_path: Path) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n\n1. [multi\nline](docs/nothere.md) and [ok](README.md)\n"})

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:3: docs/nothere.md: no such file or folder" in done.stderr
    assert "of 2 inside the repository" in done.stderr


def test_the_anchor_of_a_heading_with_emphasis_is_its_rendered_text(tmp_path: Path) -> None:
    doc = "# Results\n\n## _Quality_ table\n\n## *Speed* and __more__\n\n## `VLLM_IMAGE` and snake_case_name\n"
    good = tree(
        tmp_path / "good",
        {
            "docs/results.md": doc,
            "README.md": "[a](docs/results.md#quality-table) [b](docs/results.md#speed-and-more) "
            "[c](docs/results.md#vllm_image-and-snake_case_name)\n",
        },
    )
    bad = tree(tmp_path / "bad", {"docs/results.md": doc, "README.md": "[a](docs/results.md#_quality_-table)\n"})

    assert check(good).returncode == 0, check(good).stderr
    done = check(bad)
    assert done.returncode == 1
    assert "docs/results.md has no heading or id '_quality_-table'" in done.stderr


def test_an_id_inside_inline_code_is_no_anchor(tmp_path: Path) -> None:
    repo = tree(tmp_path, {"README.md": '# Top\n\nUse `<a id="setup">` to mark it.\n\n[go](#setup)\n'})

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:5: #setup: README.md has no heading or id 'setup'" in done.stderr


# The re-review's failing inputs (re-review of Task 28 fix round 1, N1 and N2).


def test_a_stray_backtick_in_a_list_item_or_heading_hides_no_link_after_it(tmp_path: Path) -> None:
    # A code span cannot cross a list item or a heading: the link after one is a link
    item = tree(
        tmp_path / "item",
        {"README.md": "# Top\n\n- one stray ` backtick here\n- [broken](docs/nothere.md) and `code`\n"},
    )
    heading = tree(
        tmp_path / "heading", {"README.md": "# Top\n\n## A ` heading\nText with [broken](docs/nothere.md) and `y`.\n"}
    )

    for repo in (item, heading):
        done = check(repo)
        assert done.returncode == 1, done.stdout
        assert "README.md:4: docs/nothere.md: no such file or folder" in done.stderr


def test_a_lone_underscore_in_a_heading_stays_in_its_anchor(tmp_path: Path) -> None:
    # `_` is emphasis only as a pair (an opener at a word's start, a closer at a word's end); a lone one is a character
    doc = "# A\n\n## The PS_ prefix\n\n## VLLM_* settings\n\n## _Quality_ table\n"
    wrong = tree(
        tmp_path / "wrong",
        {"docs/a.md": doc, "README.md": "[a](docs/a.md#the-ps-prefix) [b](docs/a.md#vllm-settings)\n"},
    )
    right = tree(
        tmp_path / "right",
        {
            "docs/a.md": doc,
            "README.md": "[a](docs/a.md#the-ps_-prefix) [b](docs/a.md#vllm_-settings) [c](docs/a.md#quality-table)\n",
        },
    )

    done = check(wrong)
    assert done.returncode == 1
    assert "docs/a.md has no heading or id 'the-ps-prefix'" in done.stderr
    assert "docs/a.md has no heading or id 'vllm-settings'" in done.stderr
    assert check(right).returncode == 0, check(right).stderr


# The re-review's failing inputs of round 2 (re-review of Task 28 fix round 2, NB3): a stray backtick before a block
# that interrupts a paragraph in CommonMark (a blockquote, a setext heading's underline, a thematic break) hides no
# link after it; and an ordered marker other than 1 does not interrupt a paragraph, so a link wrapped onto one is one.
INTERRUPTED = {
    "blockquote": "A paragraph with one stray ` backtick.\n> [broken](docs/nothere.md) and `code`\n",
    "setext-equals": "A ` heading\n===\nText with [broken](docs/nothere.md) and `y`.\n",
    "setext-dashes": "A ` heading\n---\nText with [broken](docs/nothere.md) and `y`.\n",
    "thematic-break": "A paragraph with one stray ` backtick.\n***\n[broken](docs/nothere.md) and `y`.\n",
}


@pytest.mark.parametrize("block", list(INTERRUPTED))
def test_a_stray_backtick_before_a_block_that_interrupts_a_paragraph_hides_no_link(tmp_path: Path, block: str) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n\n" + INTERRUPTED[block], "docs/a.md": "# A\n"})

    done = check(repo)

    assert done.returncode == 1, done.stdout
    assert "docs/nothere.md: no such file or folder" in done.stderr


def test_a_link_wrapped_onto_an_ordered_marker_but_1_is_one_link(tmp_path: Path) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n\nSee [the results of\n2) the run](docs/nothere.md) here.\n"})

    done = check(repo)

    assert done.returncode == 1, done.stdout
    assert "README.md:3: docs/nothere.md: no such file or folder" in done.stderr


# The re-review's inputs of round 3 (re-review of Task 28 fix round 3, NB-C): only a blockquote's start ends a
# paragraph (a line of up to three spaces, then `>`, after a paragraph that is not quoted). A plain line after a quoted
# one is the quoted paragraph's lazy continuation, and a line indented four spaces that starts `>` is no quote. An
# empty quote line (`>` alone) ends a quoted paragraph, as a blank line does.
LAZY = {  # the text after `# Top` and a blank line, and the line of the broken link (None: no link, status 0)
    "L1-link-wrapped-onto-a-lazy-line": ("> See [the results of\nthe run](docs/nothere.md) here.\n", 3),
    "L2-code-span-across-a-lazy-line": ("> stray ` here\nlazy [broken](docs/nothere.md) and `y`\n", None),
    "L5-link-wrapped-onto-an-indented-quote-mark": ("See [the results of\n    > the run](docs/nothere.md) here.\n", 3),
    "empty-quote-line-ends-the-paragraph": ("> one stray ` here\n>\n> [broken](docs/nothere.md) and `y`\n", 5),
}


@pytest.mark.parametrize("case", list(LAZY))
def test_a_quoted_paragraph_runs_through_its_lazy_lines_to_a_blank_or_empty_quote_line(
    tmp_path: Path, case: str
) -> None:
    text, line = LAZY[case]
    repo = tree(tmp_path, {"README.md": "# Top\n\n" + text, "docs/a.md": "# A\n"})

    done = check(repo)

    assert done.returncode == (0 if line is None else 1), done.stdout + done.stderr
    if line is not None:
        assert f"README.md:{line}: docs/nothere.md: no such file or folder" in done.stderr


# The other inputs of the four reviews that ran on small trees: the first review's (F2, one README), and the third
# re-review's one-dash setext underline and sibling ordered item.
def test_the_first_reviews_links_github_cannot_follow_fail(tmp_path: Path) -> None:
    repo = tree(
        tmp_path,
        {
            "docs/results.md": "# Results\n\n## Agent loop\n\n## _Quality_ table\n",
            "README.md": "1. [case](docs/Results.md#agent-loop)\n2. [multi\nline](docs/nothere.md)\n"
            "3. [emph](docs/results.md#_quality_-table)\n",
        },
    )

    done = check(repo)

    assert done.returncode == 1
    assert "README.md:1: docs/Results.md#agent-loop: no such file or folder (the case of a name differs)" in done.stderr
    assert "README.md:2: docs/nothere.md: no such file or folder" in done.stderr
    assert "README.md:4: docs/results.md#_quality_-table: docs/results.md has no heading or id" in done.stderr


@pytest.mark.parametrize(
    "text",
    [
        "A ` heading\n-\nText with [broken](docs/nothere.md) and `y`.\n",
        "1. one stray ` here\n2. [broken](docs/nothere.md) and `y`\n",
    ],
    ids=["setext-one-dash", "ordered-sibling-item"],
)
def test_a_stray_backtick_before_a_one_dash_underline_or_a_sibling_item_hides_no_link(
    tmp_path: Path, text: str
) -> None:
    repo = tree(tmp_path, {"README.md": "# Top\n\n" + text, "docs/a.md": "# A\n"})

    done = check(repo)

    assert done.returncode == 1, done.stdout
    assert "docs/nothere.md: no such file or folder" in done.stderr


# The first re-review's inputs (re-review of Task 28 fix round 1, F2), each on a copy of the repository's tracked files.
@pytest.fixture(scope="module")
def tracked(tmp_path_factory: pytest.TempPathFactory) -> Path:
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=False)
    if listed.returncode != 0:
        pytest.skip("not a git checkout: the repository's files cannot be listed")
    base = tmp_path_factory.mktemp("tracked")
    for name in filter(None, listed.stdout.decode().split("\0")):
        source = ROOT / name
        if source.is_file() or source.is_symlink():
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, base / name, follow_symlinks=False)
    return base


REAL_TREE = {
    "unedited": ("README.md", "", 0),
    "a-missing-anchor": ("README.md", "\nSee [the loop](docs/results.md#agent-loops).\n", 1),
    "a-file-name-in-another-case": ("README.md", "\nSee [the results](docs/Results.md).\n", 1),
    "a-folder-name-in-another-case": ("README.md", "\nSee [the results](Docs/results.md).\n", 1),
    "the-readme-in-another-case": ("docs/results.md", "\nBack to [the README](../readme.md).\n", 1),
    "an-anchor-in-another-case": ("README.md", "\nSee [the loop](docs/results.md#Agent-Loop).\n", 1),
    "a-wrapped-link-to-a-missing-file": ("README.md", "\nSee [agent\nloop](docs/result.md#agent-loop).\n", 1),
}


@pytest.mark.parametrize("probe", list(REAL_TREE))
def test_a_link_added_to_the_real_tree_gives_its_status(tracked: Path, tmp_path: Path, probe: str) -> None:
    name, text, status = REAL_TREE[probe]
    repo = tmp_path / "repo"
    shutil.copytree(tracked, repo, symlinks=True)
    with (repo / name).open("a") as file:
        file.write(text)

    done = check(repo)

    assert done.returncode == status, done.stderr
