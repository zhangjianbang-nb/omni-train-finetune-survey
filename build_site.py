#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the omni survey site from report.md."""
import re, json, sys, pathlib
import markdown

ROOT = pathlib.Path(__file__).resolve().parent
MD = ROOT / "report.md"
OUT = ROOT / "index.html"

text = MD.read_text(encoding="utf-8")

# Stats
n_chars = len(re.sub(r"\s", "", text))
n_cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
n_tables = len(re.findall(r"^\|.*\|$", text, re.M))  # rough
n_code = len(re.findall(r"^```", text, re.M)) // 2

md = markdown.Markdown(
    extensions=["tables", "fenced_code", "toc", "attr_list", "sane_lists", "md_in_html"],
    extension_configs={"toc": {"toc_depth": "2-3", "permalink": False}},
)
body = md.convert(text)
toc_html = md.toc

# Add ids to tables for styling wrapper via CSS only; wrap tables in scroll container
body = re.sub(r"(<table>)", r'<div class="table-wrap">\1', body)
body = re.sub(r"(</table>)", r"\1</div>", body)

# 附录单独起一页，且整块不跨页
if '<h2 id="a">' in body:
    body = body.replace('<h2 id="a">', '<div class="appendix"><h2 id="a">', 1) + "</div>"

# Hero stats
stats = [
    ("14", "篇论文/技术报告"),
    ("13", "个模型案例卡"),
    ("4", "类微调框架/脚本"),
    ("{:,}".format(n_cjk), "汉字正文"),
]

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Omni 模型训练与微调方法调研（2025–2026）</title>
<meta name="description" content="全模态（omni）大模型的预训练、后训练与微调方法调研：Qwen2.5/3-Omni、MiniCPM-o、Baichuan-Omni、Step-Audio 2、GLM-4-Voice、Kimi-Audio、Moshi、Phi-4-Multimodal 等 14 个模型。">
<style>
:root {{
  --paper: #fbf9f6;
  --paper-2: #f4efe7;
  --ink: #16130f;
  --muted: #6f665b;
  --accent: #0e7490;
  --accent-2: #b45309;
  --line: #e6ded2;
  --code-bg: #1c2430;
  --radius: 10px;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: "Noto Sans CJK SC", "Noto Sans SC", -apple-system, "Segoe UI", sans-serif;
  font-size: 17px;
  line-height: 1.85;
  -webkit-font-smoothing: antialiased;
}}
#progress {{
  position: fixed; top: 0; left: 0; height: 3px; width: 0%;
  background: linear-gradient(90deg, var(--accent), var(--accent-2));
  z-index: 100; transition: width .08s linear;
}}
.hero {{
  background:
    radial-gradient(1200px 500px at 15% -10%, rgba(14,116,144,.35), transparent 60%),
    radial-gradient(900px 400px at 85% 0%, rgba(180,83,9,.25), transparent 55%),
    #0d1418;
  color: #f7f3ea;
  padding: 84px 24px 64px;
  border-bottom: 1px solid #223038;
}}
.hero-inner {{ max-width: 1080px; margin: 0 auto; }}
.eyebrow {{
  font-size: 12px; letter-spacing: .22em; text-transform: uppercase;
  color: #7dd3c8; margin-bottom: 18px; font-weight: 600;
}}
.hero h1 {{
  font-family: "Noto Serif CJK SC", "Noto Serif SC", serif;
  font-size: clamp(30px, 4.6vw, 52px);
  line-height: 1.25; margin: 0 0 18px; font-weight: 700;
  letter-spacing: .01em;
}}
.hero .sub {{
  max-width: 760px; color: #c9c2b6; font-size: 17px; line-height: 1.8;
}}
.hero .sub strong {{ color: #f0b46a; font-weight: 600; }}
.stats {{
  display: flex; flex-wrap: wrap; gap: 14px; margin-top: 34px;
}}
.stat {{
  border: 1px solid rgba(255,255,255,.14);
  background: rgba(255,255,255,.04);
  border-radius: 999px; padding: 10px 18px;
  display: flex; align-items: baseline; gap: 8px;
  font-size: 13px; color: #cfc7bb;
}}
.stat b {{ font-size: 20px; color: #7dd3c8; font-weight: 700; }}
.layout {{
  max-width: 1180px; margin: 0 auto; padding: 0 24px;
  display: grid; grid-template-columns: 268px minmax(0, 1fr); gap: 48px;
  align-items: start;
}}
nav.toc {{
  position: sticky; top: 28px; max-height: calc(100vh - 56px);
  overflow-y: auto; padding: 26px 0 40px; font-size: 13.5px;
  border-right: 1px solid var(--line); padding-right: 18px;
}}
nav.toc .toc-title {{
  font-size: 11px; letter-spacing: .2em; color: var(--muted);
  text-transform: uppercase; margin-bottom: 14px; font-weight: 700;
}}
nav.toc ul {{ list-style: none; margin: 0; padding: 0; }}
nav.toc ul ul {{ padding-left: 14px; margin-top: 4px; }}
nav.toc li {{ margin: 2px 0; }}
nav.toc a {{
  color: #4d453b; text-decoration: none; display: block;
  padding: 5px 8px; border-radius: 6px; line-height: 1.5;
}}
nav.toc a:hover {{ background: var(--paper-2); color: var(--accent); }}
nav.toc > ul > li > a {{ font-weight: 600; color: #2b2620; }}
nav.toc ul ul a {{ font-size: 12.5px; color: #6f665b; }}
main {{ padding: 42px 0 100px; max-width: 880px; min-width: 0; overflow-wrap: break-word; }}
main code {{ overflow-wrap: anywhere; }}
main pre, main .table-wrap {{ max-width: 100%; }}
main h1 {{ display: none; }}
main h2 {{
  font-family: "Noto Serif CJK SC", "Noto Serif SC", serif;
  font-size: 30px; line-height: 1.35; margin: 72px 0 20px;
  padding-top: 26px; border-top: 1px solid var(--line);
  letter-spacing: .01em; font-weight: 700;
}}
main h2:first-of-type {{ border-top: none; margin-top: 0; padding-top: 0; }}
main h3 {{
  font-family: "Noto Serif CJK SC", "Noto Serif SC", serif;
  font-size: 21px; margin: 42px 0 12px; font-weight: 700; color: #1f1a14;
}}
main h4 {{ font-size: 17px; margin: 28px 0 10px; color: #2b2620; }}
main p {{ margin: 0 0 18px; }}
main strong {{ font-weight: 700; color: #0f0d0a; }}
main a {{ color: var(--accent); text-decoration: none; border-bottom: 1px solid rgba(14,116,144,.28); }}
main a:hover {{ border-bottom-color: var(--accent); }}
main ul, main ol {{ margin: 0 0 20px; padding-left: 24px; }}
main li {{ margin: 6px 0; }}
main blockquote {{
  margin: 24px 0; padding: 16px 20px;
  background: #eef6f6; border-left: 4px solid var(--accent);
  border-radius: 0 var(--radius) var(--radius) 0;
  color: #1f3d42; font-size: 16px;
}}
main blockquote p:last-child {{ margin-bottom: 0; }}
.table-wrap {{
  overflow-x: auto; margin: 24px 0; border: 1px solid var(--line);
  border-radius: var(--radius); background: #fff;
}}
table {{
  border-collapse: collapse; width: 100%; font-size: 13.5px;
  line-height: 1.65; min-width: 560px;
}}
thead th {{
  background: var(--paper-2); text-align: left; font-weight: 700;
  color: #2b2620; padding: 11px 13px; border-bottom: 1px solid var(--line);
  white-space: nowrap;
}}
tbody td {{ padding: 10px 13px; border-bottom: 1px solid #f0eae1; vertical-align: top; }}
tbody tr:last-child td {{ border-bottom: none; }}
tbody tr:nth-child(even) {{ background: #fcfaf7; }}
code {{
  font-family: "Noto Sans Mono CJK SC", "JetBrains Mono", ui-monospace, monospace;
  font-size: 13px; background: #eee7dc; padding: 2px 6px;
  border-radius: 5px; color: #6b3b0a;
}}
pre {{
  background: var(--code-bg); color: #dbe4ee; padding: 20px 22px;
  border-radius: var(--radius); overflow-x: auto; margin: 24px 0;
  font-size: 12.8px; line-height: 1.7;
  border: 1px solid #2c3845;
}}
pre code {{ background: transparent; padding: 0; color: inherit; font-size: inherit; }}
hr {{ border: none; border-top: 1px solid var(--line); margin: 46px 0; }}
.footer {{
  border-top: 1px solid var(--line); background: var(--paper-2);
  padding: 36px 24px; color: var(--muted); font-size: 13px;
}}
.footer-inner {{ max-width: 1080px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 16px; justify-content: space-between; }}
.badge {{
  display: inline-block; font-size: 11px; letter-spacing: .08em;
  padding: 3px 9px; border-radius: 999px; background: #e6f4f1;
  color: #0e7490; border: 1px solid #cfe9e4; margin-right: 6px;
}}
@media (max-width: 920px) {{
  .layout {{ grid-template-columns: minmax(0, 1fr); gap: 0; }}
  nav.toc {{ display: none; }}
  main {{ padding-top: 24px; }}
  .hero {{ padding: 56px 20px 44px; }}
}}
@media print {{
  @page {{ size: A4; margin: 18mm 15mm 20mm; }}
  #progress, nav.toc, .hero .stats {{ display: none; }}
  .hero {{ background: #fff; color: #000; padding: 0 0 20px; border-bottom: 1px solid #ccc; }}
  .hero .sub, .eyebrow {{ color: #444; }}
  body {{ font-size: 11pt; }}
  main h2, main h3, main h4 {{ page-break-after: avoid; break-after: avoid; }}
  main p {{ orphans: 3; widows: 3; }}
  thead {{ display: table-header-group; }}
  .table-wrap {{ page-break-inside: auto; }}
  tr {{ page-break-inside: avoid; }}
  pre, blockquote {{ page-break-inside: avoid; }}
  .appendix {{ page-break-before: always; page-break-inside: avoid; }}
  .footer {{ display: none; }}
  main {{ max-width: none; }}
}}
</style>
</head>
<body>
<div id="progress"></div>
<header class="hero">
  <div class="hero-inner">
    <div class="eyebrow">Survey · Omni-Modal LLM · 2025–2026</div>
    <h1>Omni 模型训练与微调方法调研</h1>
    <p class="sub">从 <strong>模态对齐</strong> 到 <strong>联合预训练</strong>，从 <strong>SFT / 蒸馏 / RL</strong> 到 <strong>说话人微调</strong>：拆解 14 个开源 omni 模型的训练配方，并给出 ms-swift / LLaMA-Factory / MiniCPM-o 的可执行微调命令。</p>
    <div class="stats">
      {stats_html}
    </div>
  </div>
</header>
<div class="layout">
  <nav class="toc">
    <div class="toc-title">目录</div>
    {toc}
  </nav>
  <main>
    {body}
  </main>
</div>
<footer class="footer">
  <div class="footer-inner">
    <div>Omni 模型训练与微调方法调研 · 2026-11-27</div>
    <div>数据来源：arXiv 论文原文 + ms-swift / LLaMA-Factory / MiniCPM-o 官方仓库</div>
  </div>
</footer>
<script>
const bar = document.getElementById('progress');
addEventListener('scroll', () => {{
  const h = document.documentElement;
  const max = h.scrollHeight - h.clientHeight;
  bar.style.width = (max > 0 ? (h.scrollTop / max) * 100 : 0) + '%';
}}, {{passive: true}});
</script>
</body>
</html>
"""

stats_html = "\n".join(
    f'<div class="stat"><b>{v}</b><span>{k}</span></div>' for v, k in stats
)
OUT.write_text(
    TEMPLATE.format(stats_html=stats_html, toc=toc_html, body=body),
    encoding="utf-8",
)
print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
print(f"chars(no ws)={n_chars} cjk={n_cjk} code_blocks={n_code}")
