#!/usr/bin/env python3
"""Print a structural report of a Reveal.js deck produced by nbconvert.

Usage:
    python scripts/deck_report.py build/slides/<name>.html

One line per slide (every leaf <section>, including figure-only subslides),
followed by totals:

    1.1    # X Confidence Models Measurements and Performance
    2.4    (figure only)                                   [1 img]
    ...
    slides: 24   images: 5

Meant to be diffed against the reference report captured in Step 0 of
docs/refactoring_plan.md. Structure only: slide order, headings, image counts.
Executed figures are re-rendered on every build, so their bytes always differ
and are deliberately not compared.
"""
import re
import sys
from html.parser import HTMLParser
from pathlib import Path


class Slide:
    def __init__(self, label):
        self.label = label
        self.heading = None
        self.images = 0
        self.is_container = False   # holds nested <section>s, not a real slide


class DeckParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []          # open <section> elements
        self.slides = []         # all Slide objects in document order
        self.top = 0
        self.sub = 0
        self.in_heading = None
        self.heading_text = []

    def handle_starttag(self, tag, attrs):
        if tag == "section":
            if self.stack:
                self.stack[-1].is_container = True
                self.sub += 1
                label = f"{self.top}.{self.sub}"
            else:
                self.top += 1
                self.sub = 0
                label = f"{self.top}"
            slide = Slide(label)
            self.slides.append(slide)
            self.stack.append(slide)
        elif tag in ("h1", "h2", "h3") and self.stack and self.stack[-1].heading is None:
            self.in_heading = tag
            self.heading_text = []
        elif tag == "img" and self.stack:
            self.stack[-1].images += 1

    def handle_endtag(self, tag):
        if tag == "section" and self.stack:
            self.stack.pop()
        elif tag == self.in_heading:
            text = "".join(self.heading_text)
            text = re.sub(r"\s+", " ", text).replace("¶", "").strip()
            prefix = {"h1": "#", "h2": "##", "h3": "###"}[tag]
            self.stack[-1].heading = f"{prefix} {text}"
            self.in_heading = None

    def handle_data(self, data):
        if self.in_heading:
            self.heading_text.append(data)


def main(path: str) -> None:
    html = Path(path).read_text(encoding="utf-8")
    parser = DeckParser()
    parser.feed(html)

    leaves = [s for s in parser.slides if not s.is_container]
    total_images = 0
    for s in leaves:
        heading = s.heading or "(figure only)"
        imgs = f"  [{s.images} img]" if s.images else ""
        print(f"{s.label:<7}{heading}{imgs}")
        total_images += s.images
    print(f"slides: {len(leaves)}   images: {total_images}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
