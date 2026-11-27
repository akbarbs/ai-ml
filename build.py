#!/usr/bin/env python3
"""Build the static site: src/*.md -> *.html. Requires: pip install markdown pygments"""
import re
from pathlib import Path

import markdown
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).parent
PAGES = [
    ("index", "Overview"),
    ("classical-ml", "1 · Classical ML"),
    ("neural-networks", "2 · Neural networks"),
    ("llm-system-design", "3 · LLMs & system design"),
    ("rag", "4 · RAG"),
    ("agents-mcp", "5 · Prompts, agents, MCP"),
    ("frameworks", "6 · Frameworks"),
    ("langchain-reference", "6a · LangChain reference"),
    ("langgraph-reference", "6b · LangGraph reference"),
    ("production-patterns", "7 · Production patterns"),
]

LATEX = re.compile(r"```latex\n(.*?)\n```", re.S)

CSS = """
:root{--bg:#fbfaf7;--fg:#1f2328;--muted:#5b6470;--line:#e2ddd3;--card:#fff;--accent:#0b6e6e;--code:#f3f0e9}
@media (prefers-color-scheme:dark){:root{--bg:#14171a;--fg:#e4e2dc;--muted:#9aa3ad;--line:#2b3138;--card:#1b1f24;--accent:#5cc8c0;--code:#1f242a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 Georgia,'Iowan Old Style','Times New Roman',serif}
a{color:var(--accent)}
.layout{display:grid;grid-template-columns:260px minmax(0,1fr);min-height:100vh}
nav.side{border-right:1px solid var(--line);padding:28px 20px;position:sticky;top:0;height:100vh;overflow:auto;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-size:14px}
nav.side .brand{font-weight:700;font-size:15px;margin-bottom:18px;display:block;color:var(--fg);text-decoration:none}
nav.side a.page{display:block;padding:6px 10px;border-radius:6px;color:var(--fg);text-decoration:none}
nav.side a.page:hover{background:var(--code)}
nav.side a.page.on{background:var(--accent);color:var(--bg)}
nav.side .toc{margin:6px 0 12px 10px;border-left:1px solid var(--line);padding-left:10px}
nav.side .toc ul{list-style:none;margin:0;padding:0}
nav.side .toc ul ul{display:none}
nav.side .toc a{display:block;padding:3px 0;color:var(--muted);text-decoration:none;font-size:13px}
nav.side .toc a:hover{color:var(--accent)}
main{padding:44px 56px 96px;max-width:920px}
h1{font-size:2.1rem;line-height:1.2;margin:0 0 .4em}
h2{font-size:1.5rem;margin:2.6em 0 .5em;padding-top:1.2em;border-top:1px solid var(--line)}
h1,h2,th,strong{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}
.table-wrap{overflow-x:auto;margin:1.2em 0}
table{border-collapse:collapse;width:100%;font-size:14.5px;font-family:system-ui,-apple-system,'Segoe UI',sans-serif}
th,td{border:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top}
th{background:var(--code)}
code{font:13.5px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--code);padding:1px 5px;border-radius:4px}
.codehilite{background:var(--code);border:1px solid var(--line);border-radius:8px;padding:14px 16px;overflow-x:auto;margin:1.2em 0}
.codehilite pre{margin:0}
.codehilite code{background:none;padding:0}
.math{overflow-x:auto;margin:1.2em 0;padding:6px 0}
.pager{display:flex;justify-content:space-between;margin-top:64px;padding-top:20px;border-top:1px solid var(--line);font-family:system-ui,sans-serif;font-size:14px}
footer{margin-top:28px;color:var(--muted);font:13px system-ui,sans-serif}
@media (max-width:860px){.layout{grid-template-columns:1fr}nav.side{position:static;height:auto;border-right:0;border-bottom:1px solid var(--line)}nav.side .toc{display:none}main{padding:28px 20px 72px}}
"""

DARK_TOKENS = """
@media (prefers-color-scheme:dark){.codehilite .k,.codehilite .kn,.codehilite .kd,.codehilite .kc,.codehilite .ow{color:#7fb4ff}
.codehilite .s,.codehilite .s1,.codehilite .s2,.codehilite .sa,.codehilite .sd,.codehilite .si{color:#e6b673}
.codehilite .c,.codehilite .c1,.codehilite .cm{color:#7d8792}
.codehilite .nf,.codehilite .nc,.codehilite .nd{color:#5cc8c0}
.codehilite .mi,.codehilite .mf{color:#d49bff}
.codehilite .n,.codehilite .p,.codehilite .o,.codehilite .nn,.codehilite .nb{color:#e4e2dc}}
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · AI/ML from First Principles</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<link rel="stylesheet" href="style.css">
</head>
<body>
<div class="layout">
<nav class="side">
<a class="brand" href="index.html">AI/ML from First Principles</a>
{nav}
</nav>
<main>
{body}
<div class="pager"><span>{prev}</span><span>{next}</span></div>
<footer>Last updated 26 November 2026.</footer>
</main>
</div>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
 onload="renderMathInElement(document.body,{{delimiters:[{{left:'\\\\[',right:'\\\\]',display:true}}]}})"></script>
</body>
</html>
"""


def render(slug: str):
    text = (ROOT / "src" / f"{slug}.md").read_text(encoding="utf-8")
    text = LATEX.sub(lambda m: f'<div class="math">\\[{m.group(1)}\\]</div>', text)
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "codehilite", "sane_lists", "toc"],
        extension_configs={
            "codehilite": {"guess_lang": False, "css_class": "codehilite"},
            "toc": {"toc_depth": "2-2"},
        },
    )
    body = md.convert(text)
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")
    return body, md.toc


def main():
    for i, (slug, title) in enumerate(PAGES):
        body, toc = render(slug)
        nav = []
        for s, t in PAGES:
            on = " on" if s == slug else ""
            nav.append(f'<a class="page{on}" href="{s}.html">{t}</a>')
            if s == slug:
                nav.append(toc)
        prev = f'<a href="{PAGES[i-1][0]}.html">← {PAGES[i-1][1]}</a>' if i else ""
        nxt = f'<a href="{PAGES[i+1][0]}.html">{PAGES[i+1][1]} →</a>' if i + 1 < len(PAGES) else ""
        html = TEMPLATE.format(title=title, nav="\n".join(nav), body=body, prev=prev, next=nxt)
        (ROOT / f"{slug}.html").write_text(html, encoding="utf-8")
    pyg = HtmlFormatter(style="friendly").get_style_defs(".codehilite")
    (ROOT / "style.css").write_text(CSS + pyg + DARK_TOKENS, encoding="utf-8")
    (ROOT / ".nojekyll").write_text("")
    print("built", len(PAGES), "pages")


if __name__ == "__main__":
    main()
