#!/usr/bin/env python3
"""Write build/index.html linking every built slide deck and notebook.

Usage:
    python scripts/build_index.py build

Lists build/slides/*.html under "Slide decks" and build/html/*.html under
"Notebooks". The link text is the page <title>, falling back to the filename.
"""
import re
import sys
from datetime import date
from pathlib import Path

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>A/B Test Methodologies</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
         max-width: 900px; margin: 0 auto; padding: 40px 20px; line-height: 1.6; background: #f5f5f5; color: #333; }}
  .container {{ background: #fff; padding: 40px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,.1); }}
  h1 {{ border-bottom: 3px solid #c0392b; padding-bottom: 10px; }}
  h2 {{ margin-top: 2em; color: #c0392b; }}
  ul {{ list-style: none; padding: 0; }}
  li {{ margin: 12px 0; padding: 14px; background: #f6f8fa; border-radius: 6px; border-left: 4px solid #c0392b; }}
  a {{ color: #0366d6; text-decoration: none; font-weight: 500; font-size: 1.05em; }}
  a:hover {{ text-decoration: underline; }}
  .path {{ color: #888; font-size: .85em; margin-left: .6em; }}
  .footer {{ margin-top: 40px; padding-top: 20px; border-top: 1px solid #e1e4e8; color: #666; font-size: .9em; }}
</style>
</head>
<body>
<div class="container">
  <h1>A/B Test Methodologies</h1>
  <p>Slide decks and notebooks on A/B testing and model-performance measurement,
     built automatically from the <a href="https://github.com/alaindemour/ABtest_methodologies">source repository</a>.</p>
  <h2>Slide decks</h2>
  <p>Reveal.js presentations. Press <kbd>o</kbd> for an overview of all slides, <kbd>f</kbd> for full screen.</p>
  <ul>{decks}</ul>
  <h2>Notebooks</h2>
  <ul>{notebooks}</ul>
  <div class="footer">Last built {today}</div>
</div>
</body>
</html>
"""


def title_of(path: Path) -> str:
    """First <h1> of the page (the notebook's opening heading); fall back to the filename."""
    html = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S)
    if not m:
        return path.stem
    text = re.sub(r"<[^>]+>", "", m.group(1))       # drop nested tags (anchor links)
    text = re.sub(r"\s+", " ", text).replace("¶", "").strip()
    return text or path.stem


def items(folder: Path) -> str:
    rows = []
    for p in sorted(folder.glob("*.html")):
        rel = p.relative_to(folder.parent).as_posix()
        rows.append(f'\n    <li><a href="{rel}">{title_of(p)}</a><span class="path">{rel}</span></li>')
    return "".join(rows) + "\n  " if rows else "\n    <li>(none built)</li>\n  "


def main(build_dir: str) -> None:
    build = Path(build_dir)
    out = build / "index.html"
    out.write_text(TEMPLATE.format(decks=items(build / "slides"),
                                   notebooks=items(build / "html"),
                                   today=date.today().isoformat()), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build")
