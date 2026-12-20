"""Correctness tests for TextConverter (Lab 7)."""

from __future__ import annotations

from pathlib import Path

from html_pages import HtmlPagesConverter
from text_converter import UnicodeFileToHtmlTextConverter


def test_unicode_converter_escapes_html_and_strips_trailing_whitespace(
    tmp_path: Path,
) -> None:
    src = tmp_path / "sample.txt"
    src.write_text('hello <world> & "friends"   \nline \'2\'\n\n', encoding="utf-8")

    converter = UnicodeFileToHtmlTextConverter(str(src))
    result = converter.convert_to_html()

    assert result == (
        "hello &lt;world&gt; &amp; &quot;friends&quot;<br />"
        "line &#x27;2&#x27;<br />"
        "<br />"
    )


def test_html_pages_converter_splits_and_renders_pages(tmp_path: Path) -> None:
    src = tmp_path / "book.txt"
    src.write_text(
        "Page 0 line 1 <tag>\n"
        "Page 0 line 2 & more   \n"
        "PAGE_BREAK\n"
        'Page 1 "quoted"\n'
        "PAGE_BREAK\n"
        "Page 2 'final'\n",
        encoding="utf-8",
    )

    converter = HtmlPagesConverter(str(src))
    assert converter.get_html_page(0) == (
        "Page 0 line 1 &lt;tag&gt;<br />Page 0 line 2 &amp; more<br />"
    )
    assert converter.get_html_page(1) == "Page 1 &quot;quoted&quot;<br />"
    assert converter.get_html_page(2) == "Page 2 &#x27;final&#x27;<br />"


def test_html_pages_converter_single_page_without_breaks(tmp_path: Path) -> None:
    src = tmp_path / "single.txt"
    src.write_text("alpha\nbeta\n", encoding="utf-8")

    converter = HtmlPagesConverter(str(src))
    assert converter.get_html_page(0) == "alpha<br />beta<br />"


def test_html_pages_converter_empty_file(tmp_path: Path) -> None:
    src = tmp_path / "empty.txt"
    src.write_text("", encoding="utf-8")

    converter = HtmlPagesConverter(str(src))
    assert converter.get_html_page(0) == ""


def test_html_pages_converter_handles_crlf_and_trailing_page_break(
    tmp_path: Path,
) -> None:
    src = tmp_path / "crlf.txt"
    src.write_bytes(b"one  \r\nPAGE_BREAK\r\ntwo\r\nPAGE_BREAK\r\n")

    converter = HtmlPagesConverter(str(src))
    assert converter.get_html_page(0) == "one<br />"
    assert converter.get_html_page(1) == "two<br />"
    assert converter.get_html_page(2) == ""
