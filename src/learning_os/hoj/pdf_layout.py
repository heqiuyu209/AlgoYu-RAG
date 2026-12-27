"""Source-bound navigation and conservative PDF cleanup."""
from collections import Counter
from dataclasses import dataclass
import re

from learning_os.hoj.pdf_text import MAX_PDF_CHARACTERS

MAX_OUTLINE = 300
_TOC = re.compile(r"^(目\s*录|(?:Table of )?Contents)$", re.IGNORECASE)
_LEADER = re.compile(r"^(.{2,160}?)[ .·．…]{5,}\s*([1-9]\d{0,3})$")
_CHAPTER = re.compile(r"^(?:第[〇零一二三四五六七八九十百\d]+[章节篇]|(?:chapter|section)\s+\d+\b)",
                      re.IGNORECASE)


class LayoutTextLimit(ValueError):
    pass


@dataclass
class PageLayout:
    text: str
    margin_lines: set[str]
    graphic: bool


def _margin_lines(page, pymupdf):
    # Use physical coordinates to find titles/URLs repeated outside the body.
    height = page.rect.height
    flags = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_IMAGES
    return {line.strip() for block in page.get_text("blocks", flags=flags)
            if block[6] == 0 and (block[3] <= height * .055 or block[1] >= height * .955)
            for line in block[4].splitlines() if 4 <= len(line.strip()) <= 200}


def _has_graphics(page):
    # Equations may be outlined glyphs with no text mapping. Mark the source
    # page for review, without inferring the symbol represented by any path.
    def glyph(drawing):
        rect = drawing["rect"]
        return drawing["type"] in {"f", "fs"} and .4 <= rect.width <= 36 and .3 <= rect.height <= 28

    return bool(page.get_images()) or sum(glyph(drawing) for drawing in page.get_drawings()) >= 4


def _toc_pages(pages):
    found = []
    for number, page in enumerate(pages[:24], 1):
        rows = [line.strip() for line in page.text.splitlines()
                if line.strip() and line.strip() not in page.margin_lines]
        markers = [i for i, line in enumerate(rows) if _LEADER.fullmatch(line)]
        title = any(_TOC.fullmatch(line) for line in rows[:12])
        if markers:
            tail = [line for line in rows[markers[-1] + 1:] if not line.isdecimal()]
            directory_only = not tail and len(markers) * 2 >= len(rows) - int(title)
            starts = title and len(markers) >= 2
            continues = bool(found) and found[-1] == number - 1 and len(markers) >= 4
            if directory_only and (starts or continues):
                found.append(number)
                continue
        if found:
            break
    return found


def _outline(bookmarks, pages, toc):
    entries, seen = [], set()

    def add(title, page, depth):
        title = " ".join(title.split())[:160]
        if (not title or not 1 <= page <= len(pages) or page in toc or
                (toc and page < toc[0]) or "://" in title or (page, title) in seen or len(entries) >= MAX_OUTLINE):
            return
        seen.add((page, title))
        entries.append({"title": title, "page": page, "level": min(8, max(1, depth))})

    # PyMuPDF destinations are physical page numbers, independent of labels.
    for level, title, page in bookmarks:
        add(title, page, level)
    if not entries:
        for number, info in enumerate(pages, 1):
            if number in toc:
                continue
            for line in info.text.splitlines():
                line = line.strip()
                if len(line) <= 160 and _CHAPTER.match(line):
                    add(line, number, 1)
    return sorted(entries, key=lambda row: row["page"])


def analyze_pdf(data, expected_pages):
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as document:
        if len(document) != expected_pages:
            raise ValueError("PDF page count mismatch")
        pages, characters = [], 0
        for page in document:
            content = page.get_text("text", sort=False)
            characters += len(content)
            if characters > MAX_PDF_CHARACTERS + 65536:
                raise LayoutTextLimit()
            pages.append(PageLayout(content, _margin_lines(page, pymupdf), _has_graphics(page)))
        bookmarks = document.get_toc()
    counts = Counter(line for page in pages for line in page.margin_lines)
    minimum = max(2, min(8, (expected_pages + 4) // 5))
    toc = _toc_pages(pages)
    topics = _outline(bookmarks, pages, toc)
    metadata = {"outline": topics, "tocPages": toc,
                "visualPages": [number for number, p in enumerate(pages, 1) if p.graphic and number not in toc]}
    margins = [{line for line in p.margin_lines if counts[line] >= minimum} for p in pages]
    return [p.text for p in pages], margins, metadata


def validate_layout(layout, page_count, empty_pages):
    if not isinstance(layout, dict) or set(layout) != {"outline", "tocPages", "visualPages"}:
        raise ValueError("Invalid PDF layout")
    for key in ("tocPages", "visualPages"):
        pages = layout[key]
        if (not isinstance(pages, list) or any(type(p) is not int or not 1 <= p <= page_count for p in pages)
                or pages != sorted(set(pages))):
            raise ValueError("Invalid physical pages")
    if not set(layout["tocPages"]) <= set(empty_pages):
        raise ValueError("Contents-only page must be omitted from index text")
    outline = layout["outline"]
    if not isinstance(outline, list) or len(outline) > MAX_OUTLINE:
        raise ValueError("Invalid outline")
    previous = 0
    for entry in outline:
        if (not isinstance(entry, dict) or set(entry) != {"title", "page", "level"}
                or not isinstance(entry["title"], str) or not 1 <= len(entry["title"]) <= 160
                or any(ord(ch) < 32 for ch in entry["title"])
                or type(entry["page"]) is not int or not max(1, previous) <= entry["page"] <= page_count
                or type(entry["level"]) is not int or not 1 <= entry["level"] <= 8):
            raise ValueError("Invalid outline entry")
        previous = entry["page"]
