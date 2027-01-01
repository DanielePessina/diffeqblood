"""Links between the Markdown files lead somewhere: to a file that is there, and to a heading that it has."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "python" / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def prose(file):
    """The page without its code, where a bracket is no link and a `#` no heading."""
    return re.sub(r"(?ms)^```.*?^```", "", file.read_text())


def headings(file):
    """The names that GitHub gives to the headings."""
    titles = re.findall(r"(?m)^#+ (.+)", prose(file))
    return {re.sub(r"[^\w\- ]", "", re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", title).lower()).strip().replace(" ", "-") for title in titles}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: str(page.relative_to(ROOT)))
def test_links_lead_somewhere(page):
    wrong = []
    for link in re.findall(r"\]\(([^)\s]+)\)", re.sub(r"`[^`\n]*`", "", prose(page))):
        if re.match(r"[a-z]+:", link):
            continue
        path, _, heading = link.partition("#")
        file = (page.parent / path).resolve() if path else page
        if not file.exists() or heading and file.suffix == ".md" and heading not in headings(file):
            wrong.append(link)
    assert not wrong


def test_every_page_is_in_the_index():
    index = (ROOT / "docs" / "README.md").read_text()
    pages = [p.name for p in (ROOT / "docs").glob("*.md") if p.name != "README.md"]
    assert [name for name in pages if f"]({name})" not in index] == []
