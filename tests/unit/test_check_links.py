"""tools/check_links.py: every link in the repository's Markdown files that points inside the repository leads to a
file or folder that exists there, and every anchor (`#name`) to a heading or an `id` of the Markdown file it names, as
GitHub makes them. Links to other sites are counted and never fetched. Each test writes a small tree of its own."""

import socket
import subprocess
import sys
from pathlib import Path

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
