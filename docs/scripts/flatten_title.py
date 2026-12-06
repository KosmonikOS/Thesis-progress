"""Flatten the filled-in title page so that LaTeX can include it.

Usage:
    python3 docs/scripts/flatten_title.py [SRC] [DST]   # default: docs/title.pdf -> docs/build/title_flat.pdf

The values typed into the fields of `title.pdf` live in form-field annotations, and
`\\includepdf` copies only the page content, so the fields come out empty in the thesis.
This script draws the field values into the page content. `.latexmkrc` runs it before
every build; it does nothing while DST is newer than SRC. Requires pypdf and Ghostscript.

Exit status: 0 = DST is up to date, 1 = flattening failed.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import BooleanObject, NameObject


logger = logging.getLogger("flatten_title")

DOCS = Path(__file__).resolve().parents[1]
DEFAULT_SRC = DOCS / "title.pdf"
DEFAULT_DST = DOCS / "build" / "title_flat.pdf"


def keep_appearances(src: Path, dst: Path) -> None:
    """Copy a PDF form with `NeedAppearances` switched off.

    Args:
        src: Filled PDF form.
        dst: Where to write the copy.
    """
    # AICODE-NOTE: with NeedAppearances=true Ghostscript redraws every field from its /DA font,
    # which has no Cyrillic glyphs, and the Russian values come out garbled. With it off,
    # Ghostscript draws the appearance streams the form editor already made, which render correctly.
    writer = PdfWriter(clone_from=src)
    root = writer._root_object
    if "/AcroForm" in root:
        root["/AcroForm"][NameObject("/NeedAppearances")] = BooleanObject(False)
    with dst.open("wb") as fh:
        writer.write(fh)


def flatten(src: Path, dst: Path) -> None:
    """Draw the form fields of `src` into its page content and write the result to `dst`.

    Args:
        src: Filled PDF form.
        dst: Flattened PDF to write; its parent directory is created if needed.

    Raises:
        FileNotFoundError: If `src` or the `gs` executable is missing.
        subprocess.CalledProcessError: If Ghostscript fails.
    """
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "title.pdf"
        keep_appearances(src, prepared)
        # Ghostscript's harmless "Stream length not defined" notes about pypdf output are
        # captured and shown only when it fails.
        subprocess.run(
            [
                "gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
                "-dPreserveAnnots=false", "-dShowAnnots=true",
                f"-sOutputFile={dst}", str(prepared),
            ],
            capture_output=True, text=True, check=True,
        )


def main() -> int:
    """Run the command-line interface.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", nargs="?", type=Path, default=DEFAULT_SRC)
    parser.add_argument("dst", nargs="?", type=Path, default=DEFAULT_DST)
    args = parser.parse_args()
    logging.basicConfig(format="%(name)s: %(message)s", level=logging.INFO)

    if args.dst.is_file() and args.src.is_file() and args.dst.stat().st_mtime >= args.src.stat().st_mtime:
        return 0
    try:
        flatten(args.src, args.dst)
    except FileNotFoundError as exc:
        logger.error("missing file or program: %s", exc.filename)
        return 1
    except subprocess.CalledProcessError as exc:
        logger.error("Ghostscript failed:\n%s", exc.stderr or exc.stdout)
        return 1
    logger.info("flattened %s -> %s", args.src.name, args.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
