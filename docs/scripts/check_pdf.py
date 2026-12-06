"""Check the built thesis PDF against the measurable formatting rules.

Usage:
    python3 docs/scripts/check_pdf.py [PDF]      # default: docs/build/thesis.pdf

Measures margins, printed page numbers, fonts and length from the PDF itself, so it catches
problems the source lint cannot see. Requires poppler (`pdftotext`, `pdffonts`).

Exit status: 0 = all checks passed (warnings allowed), 1 = a rule is violated.
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple


logger = logging.getLogger("check_pdf")

DEFAULT_PDF = Path(__file__).resolve().parents[1] / "build" / "thesis.pdf"
PT_TO_MM = 25.4 / 72
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
HEADER_ZONE_MM = 19.0  # page numbers live in the top margin, above the body
# (minimum margin in mm, tolerance in mm): the bottom gets slack because the measured box
# of the last line includes descenders below the baseline that geometry aligns to.
MARGIN_RULES = {"left": (25.0, 0.5), "right": (20.0, 0.5), "top": (20.0, 0.5), "bottom": (20.0, 1.5)}
MIN_BODY_PAGES = 40  # recommended length, appendices excluded
FALLBACK_FONT = re.compile(r"TeXGyreTermes|Tempora", re.I)
EXPECTED_FONT = re.compile(r"TimesNewRoman", re.I)
# Fonts that are fine next to Times New Roman: TeX math and the title-page placeholder.
IGNORED_FONT = re.compile(r"^(CM|EUR|MSAM|MSBM|LM|SF|OpenSans|CourierNew)", re.I)

LINE = re.compile(
    r'<line xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">\s*((?:<word[^>]*>[^<]*</word>\s*)+)',
)
WORD = re.compile(r">([^<]+)</word>")


class TextLine(NamedTuple):
    """A line of text with its bounding box in millimetres."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str


def read_pages(pdf: Path) -> list[list[TextLine]]:
    """Extract positioned text lines for every page.

    Args:
        pdf: PDF file to read.

    Returns:
        One list of lines per page, in page order.

    Raises:
        FileNotFoundError: If the PDF or `pdftotext` is missing.
        subprocess.CalledProcessError: If `pdftotext` fails.
    """
    out = subprocess.run(
        ["pdftotext", "-bbox-layout", str(pdf), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [
        [
            TextLine(
                float(a) * PT_TO_MM,
                float(b) * PT_TO_MM,
                float(c) * PT_TO_MM,
                float(d) * PT_TO_MM,
                " ".join(WORD.findall(words)),
            )
            for a, b, c, d, words in LINE.findall(chunk)
        ]
        for chunk in out.split("<page ")[1:]
    ]


def printed_number(lines: list[TextLine]) -> str | None:
    """Return the page number printed in the header zone, if any.

    Args:
        lines: Text lines of one page.

    Returns:
        The number as text, or None when the header zone has no pure-digit line.
    """
    for line in lines:
        if line.y0 < HEADER_ZONE_MM and line.text.isdigit():
            return line.text
    return None


def check_numbers(pages: list[list[TextLine]]) -> list[str]:
    """Verify the title page is unnumbered and all others print their physical number.

    Args:
        pages: Output of `read_pages`.

    Returns:
        Violation messages.
    """
    problems = []
    if pages and printed_number(pages[0]) is not None:
        problems.append("title page (page 1) must not bear a number")
    for index, lines in enumerate(pages[1:], start=2):
        shown = printed_number(lines)
        if shown != str(index):
            problems.append(
                f"page {index}: expected printed number {index} in the top {HEADER_ZONE_MM:.0f} mm, found {shown!r}",
            )
    return problems


def check_margins(pages: list[list[TextLine]]) -> list[str]:
    """Measure the smallest margin on every page except the title page.

    Args:
        pages: Output of `read_pages`.

    Returns:
        Violation messages, one per page and side.
    """
    problems = []
    for index, lines in enumerate(pages[1:], start=2):
        body = [line for line in lines if line.y0 >= HEADER_ZONE_MM]
        if not body:
            continue
        measured = {
            "left": min(line.x0 for line in body),
            "right": A4_WIDTH_MM - max(line.x1 for line in body),
            "top": min(line.y0 for line in body),
            "bottom": A4_HEIGHT_MM - max(line.y1 for line in body),
        }
        for side, (minimum, tolerance) in MARGIN_RULES.items():
            if measured[side] < minimum - tolerance:
                problems.append(f"page {index}: {side} margin {measured[side]:.1f} mm < {minimum:.0f} mm")
    return problems


def check_fonts(pdf: Path) -> tuple[list[str], list[str]]:
    """Check that text uses Times New Roman and report unexpected fonts, skipping the title page.

    The title page comes from the university form (`title.pdf`), not from LaTeX, so its fonts
    are outside the thesis's control.

    Args:
        pdf: PDF file to inspect.

    Returns:
        (errors, warnings).

    Raises:
        FileNotFoundError: If `pdffonts` is missing.
    """
    rows = subprocess.run(
        ["pdffonts", "-f", "2", str(pdf)], capture_output=True, text=True, check=True,
    ).stdout.splitlines()[2:]
    names = [row.split()[0].split("+")[-1] for row in rows if row.strip()]
    errors, warnings = [], []
    if not any(EXPECTED_FONT.search(n) for n in names):
        errors.append("Times New Roman is not embedded in the PDF")
    errors += [
        f"fallback font in PDF: {n} (not Times New Roman)"
        for n in names
        if FALLBACK_FONT.search(n)
    ]
    warnings += [
        f"unexpected font: {n}"
        for n in names
        if not (
            EXPECTED_FONT.search(n)
            or IGNORED_FONT.match(n)
            or FALLBACK_FONT.search(n)
        )
    ]
    return errors, warnings


def body_page_count(pages: list[list[TextLine]]) -> int:
    """Count pages before the first appendix (appendices do not count towards the length).

    Args:
        pages: Output of `read_pages`.

    Returns:
        Number of pages up to, not including, the first page headed "Appendix A".
    """
    for index, lines in enumerate(pages):
        if any(re.fullmatch(r"Appendix A", line.text) for line in lines):
            return index
    return len(pages)


def main(argv: list[str] | None = None) -> int:
    """Run all PDF checks.

    Args:
        argv: Command-line arguments (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", nargs="?", type=Path, default=DEFAULT_PDF)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    pages = read_pages(args.pdf)
    font_errors, font_warnings = check_fonts(args.pdf)
    errors = check_numbers(pages) + check_margins(pages) + font_errors
    warnings = font_warnings
    body = body_page_count(pages)
    if body < MIN_BODY_PAGES:
        warnings.append(
            f"length is {body} pages without appendices; at least {MIN_BODY_PAGES} are required",
        )
    for message in errors:
        logger.error("error: %s", message)
    for message in warnings:
        logger.warning("warning: %s", message)
    logger.info("%d page(s), %d error(s), %d warning(s)", len(pages), len(errors), len(warnings))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
