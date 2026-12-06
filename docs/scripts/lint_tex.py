"""Lint the thesis LaTeX sources against the university template conventions.

Usage:
    python3 docs/scripts/lint_tex.py [--final] [FILE ...]
    python3 docs/scripts/lint_tex.py --hook < event.json   # Claude Code PostToolUse hook

With no FILE arguments every chapter and `ref.bib` is checked. Cross-file checks
(duplicate labels, undefined references and citations) always see all chapters.
`--final` turns every warning into an error (use before submission).

Exit status: 0 = clean, 1 = errors found, 2 = errors found in hook mode (the status
Claude Code uses to feed stderr back to the model).
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple


logger = logging.getLogger("lint_tex")

DOCS_DIR = Path(__file__).resolve().parents[1]
CHAPTERS_DIR = DOCS_DIR / "chapters"
BIB_FILE = DOCS_DIR / "ref.bib"
THESIS_FILE = DOCS_DIR / "thesis.tex"
GRAPHIC_DIRS = (DOCS_DIR, DOCS_DIR / "figs")
GRAPHIC_EXTENSIONS = ("", ".pdf", ".png", ".jpg", ".jpeg")

ERROR = "error"
WARNING = "warning"

# Label prefix required by the innermost numbered environment (or sectioning command).
ENV_PREFIX = {
    "figure": "fig",
    "figure*": "fig",
    "subfigure": "fig",
    "table": "tab",
    "table*": "tab",
    "longtable": "tab",
    "equation": "eq",
    "align": "eq",
    "gather": "eq",
    "multline": "eq",
    "theorem": "thm",
    "lemma": "lem",
    "corollary": "cor",
    "proposition": "prop",
    "definition": "def",
}
SECTION_PREFIX = {
    "chapter": "chap",
    "section": "sec",
    "subsection": "sec",
    "subsubsection": "sec",
    "paragraph": "sec",
}
FLOAT_ENVS = frozenset({"figure", "figure*", "table", "table*", "longtable"})
LABEL_SUFFIX = re.compile(r"[a-z0-9_]+")

VERBATIM = re.compile(r"\\begin\{(verbatim|lstlisting|minted)\}.*?\\end\{\1\}", re.S)
COMMENT = re.compile(r"(?<!\\)%[^\n]*")
MATH_ENV = re.compile(r"\\begin\{(equation|align|gather|multline)(\*?)\}.*?\\end\{\1\2\}", re.S)
INLINE_MATH = re.compile(r"\$[^$]*\$", re.S)
OPAQUE_ARGS = re.compile(
    r"\\(?:url|label|ref|eqref|pageref|pic|tab|cite|autocite|parencite|textcite"
    r"|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}",
)
TOKEN = re.compile(
    r"(?P<begin>\\begin\{(?P<benv>[A-Za-z*]+)\})"
    r"|(?P<end>\\end\{(?P<eenv>[A-Za-z*]+)\})"
    r"|(?P<sect>\\(?P<sname>chapter|section|subsection|subsubsection|paragraph)\*?(?![A-Za-z]))"
    r"|(?P<caption>\\caption(?![A-Za-z]))"
    r"|(?P<label>\\label\{(?P<lname>[^}]*)\})"
    r"|(?P<graphic>\\includegraphics(?![A-Za-z]))"
    r"|(?P<endfirst>\\endfirsthead)",
)
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
REF = re.compile(r"\\(?:ref|eqref|pageref|autoref|pic|tab)\{([^}]*)\}")
CITE = re.compile(
    r"\\(?:cite|autocite|parencite|textcite|footcite|citeauthor|citeyear)"
    r"(?:\[[^\]]*\])*\{([^}]*)\}",
)
BIB_ENTRY = re.compile(r"^\s*@(\w+)\s*[{(]\s*([^,\s]+)\s*,", re.M)
BIB_FIELD = re.compile(r"(?:^|,)\s*(\w+)\s*=", re.M)
BIB_SKIPPED_TYPES = frozenset({"string", "comment", "preamble"})


class Issue(NamedTuple):
    """A single lint finding."""

    path: Path
    line: int
    severity: str
    code: str
    message: str


class Rule(NamedTuple):
    """A regex rule applied to chapter text."""

    pattern: re.Pattern[str]
    code: str
    severity: str
    message: str
    prose_only: bool = False  # True: match on text with math/macro arguments blanked


RULES = (
    Rule(
        re.compile(
            r"\\(?:usepackage|documentclass|setstretch|linespread|fontsize|selectfont"
            r"|geometry|newgeometry|setmarginsrb|setpapersize|pagestyle|hypersetup"
            r"|captionsetup|baselinestretch)(?![A-Za-z])",
        ),
        "preamble-command",
        ERROR,
        "formatting is configured once in thesis.tex; do not change it in chapters",
    ),
    Rule(
        re.compile(r"\\(?:newcommand|renewcommand|DeclareMathOperator|newtheorem)(?![A-Za-z])"),
        "preamble-macro",
        WARNING,
        "define macros and environments in the thesis.tex preamble, not in a chapter",
    ),
    Rule(
        re.compile(r"\$\$"),
        "display-math",
        ERROR,
        "use equation/align instead of $$...$$ so equations are numbered and referenceable",
    ),
    Rule(re.compile(r"\\begin\{eqnarray\*?\}"), "eqnarray", ERROR, "eqnarray is obsolete; use align"),
    Rule(
        re.compile(r"\\(?:tiny|scriptsize|footnotesize|small|large|Large|LARGE|huge|Huge)(?![A-Za-z])"),
        "font-size",
        WARNING,
        "keep one type size in the body; avoid manual size switches",
    ),
    Rule(
        re.compile(r"\\(?:vspace|hspace|newpage|clearpage|pagebreak)(?![A-Za-z])"),
        "manual-spacing",
        WARNING,
        "avoid manual spacing/page breaks; let the layout engine place content",
    ),
    Rule(
        re.compile(
            r"\b(?:Figs?\.|Figure|Tab\.|Table|Chapter|Section|Sec\.|Equation|Eq\.|Theorem"
            r"|Thm\.|Lemma|Definition)~?\s*\d",
        ),
        "hardcoded-number",
        ERROR,
        "hard-coded number; reference it with \\ref{} (or \\pic{}/\\tab{})",
        prose_only=True,
    ),
    Rule(
        re.compile(r'"'),
        "straight-quote",
        ERROR,
        "straight \" quote; use `text'' or \\enquote{text}",
        prose_only=True,
    ),
    Rule(
        re.compile(r"(?<=[^\s~(\[])\\(?:cite|autocite|parencite|textcite)(?![A-Za-z])"),
        "cite-spacing",
        WARNING,
        "IEEE style needs a space (or ~) before the citation: 'text [1]'",
    ),
    Rule(
        re.compile(r"[.,;:]\s*\\(?:cite|autocite|parencite|textcite)(?![A-Za-z])"),
        "cite-punctuation",
        WARNING,
        "IEEE puts the citation before the closing punctuation: 'text [1].'",
    ),
)

# Template sample content that must be replaced before submission.
REMNANTS = Rule(
    re.compile(
        r"\\[Bb]lindtext|Optional running chapter heading|Second Chapter Heading"
        r"|Optional table of contents heading|want to appear in the List of Tables"
        r"|My abstract starts from here|^\s*\\ldots\s*$|I'm a ",
        re.M,
    ),
    "template-remnant",
    WARNING,
    "placeholder text from the university template; replace or remove it",
)


@dataclass
class Frame:
    """Bookkeeping for one open figure/table environment."""

    name: str
    line: int
    graphic: int | None = None
    caption: int | None = None
    label: int | None = None
    tabular: int | None = None
    endfirsthead: int | None = None
    caption_text: str = ""


@dataclass
class FileScan:
    """Everything collected from one source file."""

    path: Path
    labels: list[tuple[str, int]] = field(default_factory=list)
    refs: list[tuple[str, int]] = field(default_factory=list)
    cites: list[tuple[str, int]] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)


def blank(match: re.Match[str]) -> str:
    """Replace a match with spaces, keeping newlines so offsets and lines survive.

    Args:
        match: The regex match to blank out.

    Returns:
        A string of the same length as the match.
    """
    return re.sub(r"[^\n]", " ", match.group(0))


def strip_comments(text: str) -> str:
    """Remove LaTeX comments and verbatim bodies while preserving line numbers.

    Args:
        text: Raw file content.

    Returns:
        Text with the same number of lines but without comments/verbatim content.
    """
    text = VERBATIM.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return COMMENT.sub("", text)


def to_prose(clean: str) -> str:
    """Blank math and macro arguments so prose-only rules ignore them.

    Args:
        clean: Comment-free text from `strip_comments`.

    Returns:
        Text of identical length where math, URLs, labels, and citations are spaces.
    """
    text = clean.replace(r"\$", "  ")
    text = MATH_ENV.sub(blank, text)
    text = INLINE_MATH.sub(blank, text)
    return OPAQUE_ARGS.sub(blank, text)


def read_group(text: str, pos: int, open_ch: str, close_ch: str) -> tuple[str, int] | None:
    """Read a balanced bracket/brace group after optional whitespace.

    Args:
        text: Source text.
        pos: Offset to start from.
        open_ch: Opening delimiter.
        close_ch: Closing delimiter.

    Returns:
        The group content and the offset after it, or None if no group starts here.
    """
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos >= len(text) or text[pos] != open_ch:
        return None
    depth, start = 0, pos
    while pos < len(text):
        ch = text[pos]
        if ch == "\\":
            pos += 2
            continue
        depth += ch == open_ch
        depth -= ch == close_ch
        pos += 1
        if depth == 0:
            return text[start + 1 : pos - 1], pos
    return None


def caption_text(clean: str, end: int) -> str:
    r"""Extract the long caption text following a `\\caption` command.

    Args:
        clean: Comment-free text.
        end: Offset right after `\\caption`.

    Returns:
        The caption body (empty string if it cannot be parsed).
    """
    short = read_group(clean, end, "[", "]")
    body = read_group(clean, short[1] if short else end, "{", "}")
    return body[0].strip() if body else ""


def check_frame(frame: Frame, path: Path) -> list[Issue]:
    """Validate structure and caption placement of a finished float.

    Args:
        frame: The closed figure/table/longtable record.
        path: File the float belongs to.

    Returns:
        Issues found in this float.
    """
    kind = "figure" if frame.name.startswith("figure") else "table"
    issues: list[Issue] = []

    def add(severity: str, code: str, message: str) -> None:
        issues.append(Issue(path, frame.line, severity, code, message))

    if frame.caption is None:
        add(ERROR, "float-caption", f"{frame.name} has no \\caption")
        return issues
    if frame.label is None:
        add(WARNING, "float-label", f"{frame.name} has no \\label (it cannot be referenced)")
    elif frame.label < frame.caption:
        add(ERROR, "label-before-caption", "\\label must come after \\caption, or \\ref gives the wrong number")
    if kind == "figure":
        if frame.graphic is not None and frame.caption < frame.graphic:
            add(ERROR, "caption-position", "figure captions go below the figure")
        if frame.caption_text and not frame.caption_text.endswith("."):
            add(WARNING, "caption-style", "figure captions are sentences ending with a period")
    else:
        if frame.tabular is not None and frame.caption > frame.tabular:
            add(ERROR, "caption-position", "table captions go above the table")
        if frame.endfirsthead is not None and frame.caption > frame.endfirsthead:
            add(ERROR, "caption-position", "longtable \\caption must precede \\endfirsthead")
        if frame.caption_text.endswith("."):
            add(WARNING, "caption-style", "table captions are Title Case without a final period")
        if frame.name != "longtable":
            add(WARNING, "table-float", "the template demonstrates longtable; confirm a table float is intended")
    return issues


def scan_chapter(path: Path) -> FileScan:
    """Scan one chapter file for rule violations and cross-reference data.

    Args:
        path: Chapter `.tex` file.

    Returns:
        The collected labels, references, citations, and issues.

    Raises:
        OSError: If the file cannot be read.
    """
    scan = FileScan(path)
    clean = strip_comments(path.read_text(encoding="utf-8"))
    prose = to_prose(clean)
    starts = [0] + [i + 1 for i, ch in enumerate(clean) if ch == "\n"]

    def line_of(pos: int) -> int:
        return bisect.bisect_right(starts, pos)

    for rule in (*RULES, REMNANTS):
        haystack = prose if rule.prose_only else clean
        for m in rule.pattern.finditer(haystack):
            scan.issues.append(Issue(path, line_of(m.start()), rule.severity, rule.code, rule.message))

    if path.name.startswith("chapter") and not clean.lstrip().startswith("\\chapter"):
        scan.issues.append(Issue(path, 1, ERROR, "chapter-start", "a chapter file must begin with \\chapter{...}"))

    for m in GRAPHIC.finditer(clean):
        name = m.group(1).strip()
        if not any((d / f"{name}{ext}").is_file() for d in GRAPHIC_DIRS for ext in GRAPHIC_EXTENSIONS):
            scan.issues.append(
                Issue(
                    path,
                    line_of(m.start()),
                    ERROR,
                    "missing-graphic",
                    f"image '{name}' not found in docs/ or docs/figs/",
                ),
            )
    for m in REF.finditer(clean):
        scan.refs.append((m.group(1).strip(), line_of(m.start())))
    for m in CITE.finditer(clean):
        scan.cites.extend((key.strip(), line_of(m.start())) for key in m.group(1).split(",") if key.strip())

    stack: list[Frame | str] = []
    section_prefix: str | None = None
    for m in TOKEN.finditer(clean):
        pos, line = m.start(), line_of(m.start())
        if m.group("begin"):
            env = m.group("benv")
            if env == "tabular" and stack and isinstance(stack[-1], Frame):
                stack[-1].tabular = stack[-1].tabular or pos
            stack.append(Frame(env, line) if env in FLOAT_ENVS else env)
        elif m.group("end"):
            env = m.group("eenv")
            while stack:
                top = stack.pop()
                if (top.name if isinstance(top, Frame) else top) == env:
                    if isinstance(top, Frame):
                        scan.issues.extend(check_frame(top, path))
                    break
        elif m.group("sect"):
            section_prefix = SECTION_PREFIX[m.group("sname")]
        elif m.group("caption"):
            frame = next((f for f in reversed(stack) if isinstance(f, Frame)), None)
            if frame is not None:
                frame.caption = pos
                frame.caption_text = caption_text(clean, m.end())
        elif m.group("graphic"):
            frame = next((f for f in reversed(stack) if isinstance(f, Frame)), None)
            if frame is not None and frame.graphic is None:
                frame.graphic = pos
        elif m.group("endfirst"):
            frame = next((f for f in reversed(stack) if isinstance(f, Frame)), None)
            if frame is not None:
                frame.endfirsthead = pos
        elif m.group("label"):
            name = m.group("lname").strip()
            scan.labels.append((name, line))
            frame = next((f for f in reversed(stack) if isinstance(f, Frame)), None)
            if frame is not None:
                frame.label = pos
            scan.issues.extend(check_label(name, stack, section_prefix, path, line))

    if path.name.startswith("chapter") and not any(n.startswith("chap:") for n, _ in scan.labels):
        scan.issues.append(Issue(path, 1, WARNING, "chapter-label", "chapter has no \\label{chap:...}"))
    if any(name == "chap:intro" for name, _ in scan.labels):
        scan.issues.extend(check_introduction(path, clean))
    return scan


# The introduction states these five elements.
INTRO_ELEMENTS = (
    ("relevance", re.compile(r"relevan|actualit", re.I)),
    ("aim", re.compile(r"\baims?\b|\bgoals?\b", re.I)),
    ("objectives", re.compile(r"objective|\btasks?\b", re.I)),
    ("object of research", re.compile(r"object of|research object", re.I)),
    ("novelty", re.compile(r"novelt", re.I)),
)


def check_introduction(path: Path, clean: str) -> list[Issue]:
    """Warn when the introduction does not mention every required element.

    Args:
        path: Introduction chapter file.
        clean: Its comment-free text.

    Returns:
        One warning listing the missing elements, or nothing. This is a keyword heuristic.
    """
    missing = [name for name, pattern in INTRO_ELEMENTS if not pattern.search(clean)]
    if not missing:
        return []
    return [
        Issue(path, 1, WARNING, "intro-content", "introduction must cover: missing " + ", ".join(missing)),
    ]


def check_label(name: str, stack: list[Frame | str], section_prefix: str | None, path: Path, line: int) -> list[Issue]:
    """Check a label's prefix against the environment it sits in.

    Args:
        name: Label text.
        stack: Currently open environments (innermost last).
        section_prefix: Prefix implied by the last sectioning command.
        path: File containing the label.
        line: Line of the label.

    Returns:
        Issues for a wrong prefix or malformed name.
    """
    prefix = section_prefix
    for item in reversed(stack):
        env = item.name if isinstance(item, Frame) else item
        if env in ENV_PREFIX:
            prefix = ENV_PREFIX[env]
            break
    if prefix is None:
        return []
    head, _, tail = name.partition(":")
    if head != prefix or not tail:
        return [Issue(path, line, ERROR, "label-prefix", f"label '{name}' must start with '{prefix}:'")]
    if not LABEL_SUFFIX.fullmatch(tail):
        return [
            Issue(
                path,
                line,
                WARNING,
                "label-name",
                f"label '{name}': use lowercase letters, digits and '_' after the prefix",
            ),
        ]
    return []


def scan_bib(path: Path) -> tuple[FileScan, set[str]]:
    """Check the bibliography file for duplicate keys and missing core fields.

    Args:
        path: `ref.bib` path.

    Returns:
        The scan with issues, and the set of defined citation keys.

    Raises:
        OSError: If the file cannot be read.
    """
    scan = FileScan(path)
    text = path.read_text(encoding="utf-8")
    entries = [m for m in BIB_ENTRY.finditer(text) if m.group(1).lower() not in BIB_SKIPPED_TYPES]
    seen: set[str] = set()
    for i, m in enumerate(entries):
        line = text.count("\n", 0, m.start()) + 1
        key = m.group(2)
        if key in seen:
            scan.issues.append(Issue(path, line, ERROR, "bib-duplicate", f"duplicate key '{key}'"))
        seen.add(key)
        body = text[m.end() : entries[i + 1].start() if i + 1 < len(entries) else len(text)]
        fields = {f.lower() for f in BIB_FIELD.findall(body)}
        if "crossref" in fields:
            continue
        for needed, options in (("title", {"title"}), ("year", {"year", "date"})):
            if not options & fields:
                scan.issues.append(Issue(path, line, WARNING, "bib-field", f"entry '{key}' has no {needed}"))
    return scan, seen


def check_cross_references(scans: list[FileScan], bib_keys: set[str]) -> list[Issue]:
    """Find duplicate labels and undefined references/citations across files.

    Args:
        scans: Scans of all chapters.
        bib_keys: Citation keys defined in `ref.bib`.

    Returns:
        Cross-file issues.
    """
    issues: list[Issue] = []
    defined: dict[str, tuple[Path, int]] = {}
    for scan in scans:
        for name, line in scan.labels:
            if name in defined:
                first_path, first_line = defined[name]
                issues.append(
                    Issue(
                        scan.path,
                        line,
                        ERROR,
                        "label-duplicate",
                        f"label '{name}' already defined at {first_path.name}:{first_line}",
                    ),
                )
            else:
                defined[name] = (scan.path, line)
    for scan in scans:
        issues.extend(
            Issue(scan.path, line, WARNING, "undefined-ref", f"\\ref to undefined label '{name}'")
            for name, line in scan.refs
            if name not in defined
        )
        issues.extend(
            Issue(scan.path, line, WARNING, "undefined-cite", f"citation key '{key}' not in ref.bib")
            for key, line in scan.cites
            if key not in bib_keys
        )
    return issues


# Mandated preamble settings:
# (code, pattern on comment-free thesis.tex, message).
PREAMBLE_REQUIREMENTS = (
    ("font-size", r"\\documentclass\[[^\]]*\b14pt\b", "base font size must be 14pt"),
    ("paper", r"\\documentclass\[[^\]]*\ba4paper\b", "paper must be A4"),
    ("spacing", r"\\setstretch\{1\.5\}", "line spacing must be \\setstretch{1.5}"),
    ("font", r"\\setmainfont\{Times New Roman\}", "main font must be Times New Roman"),
    (
        "margins",
        r"\\usepackage\[(?=[^\]]*\bleft=25mm)(?=[^\]]*\bright=20mm)(?=[^\]]*\btop=20mm)(?=[^\]]*\bbottom=20mm)[^\]]*\]\{geometry\}",
        "geometry must give left=25mm and right/top/bottom=20mm",
    ),
    (
        "black-text",
        r"\\hypersetup\{(?=[^}]*linkcolor=black)(?=[^}]*citecolor=black)(?=[^}]*urlcolor=black)[^}]*\}",
        "hyperref links must be black (link, cite and url colours)",
    ),
    (
        "page-numbers",
        r"\\fancypagestyle\{plain\}[\s\S]{0,200}?\\thepage",
        "plain page style (chapter openings) must print the page number",
    ),
    (
        "page-counter",
        r"\A(?![\s\S]*\\setcounter\{page\}\{\d)",
        "no hard-coded \\setcounter{page}{N}; numbering must stay continuous",
    ),
)


def check_preamble(path: Path) -> list[Issue]:
    """Verify that the mandated settings are present in thesis.tex.

    Args:
        path: Path to thesis.tex.

    Returns:
        An error for every missing or changed setting.

    Raises:
        OSError: If the file cannot be read.
    """
    text = strip_comments(path.read_text(encoding="utf-8"))
    return [
        Issue(path, 1, ERROR, f"preamble-{code}", message)
        for code, pattern, message in PREAMBLE_REQUIREMENTS
        if not re.search(pattern, text, re.M)
    ]


def hook_target() -> Path | None:
    """Read a Claude Code hook event from stdin and return the edited thesis file.

    Returns:
        The edited chapter/bib path, or None if the event is unrelated.
    """
    try:
        event = json.load(sys.stdin)
        raw = (event.get("tool_input") or {}).get("file_path")
    except (json.JSONDecodeError, AttributeError):
        return None
    if not raw:
        return None
    target = Path(raw).resolve()
    if (target.parent == CHAPTERS_DIR and target.suffix == ".tex") or target in (BIB_FILE, THESIS_FILE):
        return target
    return None


def run(selected: set[Path] | None, final: bool) -> list[Issue]:
    """Lint all sources and return the findings for the selected files.

    Args:
        selected: Files to report on, or None for everything.
        final: If True, promote warnings to errors.

    Returns:
        Sorted issues.
    """
    scans = [scan_chapter(p) for p in sorted(CHAPTERS_DIR.glob("*.tex"))]
    bib_scan, bib_keys = scan_bib(BIB_FILE)
    issues = [i for s in (*scans, bib_scan) for i in s.issues] + check_cross_references(scans, bib_keys)
    issues += check_preamble(THESIS_FILE)
    if selected is not None:
        issues = [i for i in issues if i.path.resolve() in selected]
    if final:
        issues = [i._replace(severity=ERROR) for i in issues]
    unique = {(i.path, i.line, i.code): i for i in issues}  # one report per line and rule
    return sorted(unique.values(), key=lambda i: (str(i.path), i.line, i.code))


def main(argv: list[str] | None = None) -> int:
    """Run the linter.

    Args:
        argv: Command-line arguments (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path, help="chapter .tex files or ref.bib (default: all)")
    parser.add_argument("--final", action="store_true", help="treat warnings as errors")
    parser.add_argument("--hook", action="store_true", help="read a Claude Code hook event on stdin")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    selected = {p.resolve() for p in args.files} or None
    if args.hook:
        target = hook_target()
        if target is None:
            return 0
        selected = {target}

    issues = run(selected, args.final)
    if args.hook:
        issues = [i for i in issues if i.severity == ERROR]
    for issue in issues:
        level = logging.ERROR if issue.severity == ERROR else logging.WARNING
        rel = issue.path.relative_to(DOCS_DIR.parent)
        logger.log(level, "%s:%d: %s [%s] %s", rel, issue.line, issue.severity, issue.code, issue.message)
    errors = sum(i.severity == ERROR for i in issues)
    if not args.hook:
        logger.info("%d error(s), %d warning(s)", errors, len(issues) - errors)
    if errors:
        return 2 if args.hook else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
