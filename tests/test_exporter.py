import re

from pybtex.database import parse_file

from panoptes.bibliography import latex_escape, render_bibtex
from panoptes.exporter import write_artifacts
from panoptes.hooks import CitationRegistry, cited_keys


def test_latex_escaping(paper):
    assert latex_escape(paper.title) == r"R\&D 50\% \#1\_data"
    assert "@misc{A2020," in render_bibtex([paper])
    paper.venue = "Test Conference"
    assert "@inproceedings{A2020," in render_bibtex([paper])


def test_export_citation_parity_and_slug(paper, tmp_path):
    registry = CitationRegistry()
    registry.register(paper)
    for key in ("used", "unused"):
        registry.register(
            paper.model_copy(update={"citekey": key, "title": key, "doi": None, "venue": "Journal"})
        )
    paths = write_artifacts(
        output_dir=tmp_path,
        slug="../../Review",
        registry=registry,
        markdown_body=r"See \cite{used} and [@bad].",
        seed_keys=["A2020"],
        citekeys=["used", "unused", "invented"],
        idea='A "quoted" topic',
        run_id="demo",
    )
    assert paths.markdown_path.parent.parent == tmp_path
    assert paths.markdown_path.name == "review_deep_review.md"
    text = paths.markdown_path.read_text()
    bib = paths.bibtex_path.read_text()
    assert "verified_citations_count: 2" in text and "DOI 10.5555/a_b" in text
    assert set(cited_keys(text)) == set(re.findall(r"@\w+\{([^,]+),", bib)) == {"A2020", "used"}
    assert set(parse_file(str(paths.bibtex_path)).entries) == {"A2020", "used"}
    assert paths.dropped == ["bad", "invented"]
