"""Read and replace the current learning progress in a Markdown file."""

import os
import re
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


_HEADINGS = ("已想通", "未解决的卡点", "最后停在哪一步")
_SECTION_HEADING = re.compile(r"##[ \t]+(.*)")
_CODE_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


@dataclass
class Progress:
    understood: str
    blockers: str
    stopping_point: str


def _parse_markdown(markdown: str) -> Progress:
    headings = []
    bodies = [[]]
    open_fence = None
    for line in markdown.split("\n"):
        fence_match = _CODE_FENCE.fullmatch(line)
        if fence_match:
            marker, suffix = fence_match.groups()
            if open_fence is None:
                if marker.startswith("~") or "`" not in suffix:
                    open_fence = marker
            elif marker.startswith(open_fence) and not suffix.strip(" \t"):
                open_fence = None
        elif open_fence is None:
            heading_match = _SECTION_HEADING.fullmatch(line)
            if heading_match:
                headings.append(heading_match[1])
                bodies.append([])
                continue
        bodies[-1].append(line)

    preamble, *sections = bodies
    if any(line.strip() for line in preamble) or tuple(headings) != _HEADINGS:
        expected = "、".join(_HEADINGS)
        raise ValueError(f"进度文档需要依次包含三个二级标题：{expected}")
    understood, blockers, stopping_point = (
        "\n".join(lines).strip("\n") for lines in sections
    )
    return Progress(understood, blockers, stopping_point)


def _render_markdown(progress: Progress) -> str:
    bodies = (progress.understood, progress.blockers, progress.stopping_point)
    sections = []
    for heading, body in zip(_HEADINGS, bodies):
        body = body.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
        sections.append(f"## {heading}\n\n{body}" if body else f"## {heading}")
    return "\n\n".join(sections) + "\n"


def load_progress(path: str | Path) -> Progress | None:
    """Return None for a missing document and report unreadable or invalid files."""
    path = Path(path)
    try:
        markdown = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        return _parse_markdown(markdown)
    except ValueError as error:
        raise ValueError(f"{path}：{error}") from error


def save_progress(path: str | Path, progress: Progress) -> None:
    """Replace the current document only after a new snapshot has been written."""
    path = Path(path)
    markdown = _render_markdown(progress)
    _parse_markdown(markdown)
    load_progress(path)  # Preserve malformed or unreadable existing documents.

    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(markdown)
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)
