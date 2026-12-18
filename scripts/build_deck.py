#!/usr/bin/env python3
"""Build a self-contained Reveal.js deck from a slide-annotated notebook.

Usage:
    python scripts/build_deck.py <notebook.ipynb> <output.html>

What it does:
  1. jupyter nbconvert --to slides --execute, hiding code in cells tagged
     `remove-input`.
  2. Inlines every referenced image (jpg/png/gif/svg/webp) as base64 so the
     HTML file can be mailed or opened anywhere on its own.

WHY --execute is required:
  nbstripout strips all cell outputs on every git operation (see
  .gitattributes), so the notebook on disk never has stored outputs. Without
  --execute, cells tagged remove-input would show nothing at all: code hidden,
  output missing. --execute runs the notebook in a temporary kernel before
  converting and does not modify the .ipynb on disk.

Image paths in the notebook are resolved relative to the NOTEBOOK's directory,
not the current working directory, so this script keeps working when notebooks
live in a subdirectory such as slides/.
"""
import base64
import mimetypes
import re
import subprocess
import sys
from pathlib import Path

IMG_RE = re.compile(r'src="([^"]+\.(?:jpg|jpeg|png|gif|svg|webp))"', re.IGNORECASE)


def convert(notebook: Path, output: Path) -> Path:
    """Run nbconvert. Returns the path nbconvert wrote (always *.slides.html)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "jupyter", "nbconvert", str(notebook),
        "--to", "slides",
        "--execute",
        "--ExecutePreprocessor.timeout=600",
        '--TagRemovePreprocessor.remove_input_tags=["remove-input"]',
        "--output-dir", str(output.parent),
        "--output", output.stem,
    ]
    subprocess.run(cmd, check=True)
    return output.parent / f"{output.stem}.slides.html"


def inline_images(html: str, base_dir: Path) -> str:
    def repl(match: re.Match) -> str:
        src = match.group(1)
        if src.startswith("data:"):
            return match.group(0)
        img = (base_dir / src).resolve()
        if not img.exists():
            print(f"  Skipping missing image: {src}")
            return match.group(0)
        mime = mimetypes.guess_type(str(img))[0] or "image/jpeg"
        b64 = base64.b64encode(img.read_bytes()).decode("ascii")
        print(f"  Inlined: {src} ({img.stat().st_size // 1024} KB)")
        return f'src="data:{mime};base64,{b64}"'

    return IMG_RE.sub(repl, html)


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        sys.exit(__doc__)
    notebook = Path(argv[1]).resolve()
    output = Path(argv[2]).resolve()
    if not notebook.exists():
        sys.exit(f"Notebook not found: {notebook}")

    print(f"Building {notebook.name} -> {output}")
    produced = convert(notebook, output)
    html = inline_images(produced.read_text(encoding="utf-8"), notebook.parent)
    output.write_text(html, encoding="utf-8")
    if produced != output:
        produced.unlink()
    print(f"Done. Self-contained slide deck: {len(html) // 1024} KB -> {output}")


if __name__ == "__main__":
    main(sys.argv)
