"""HTML/CSS/JS templates for standalone briefings and the drafts index page."""

from __future__ import annotations

_CSS = """
  :root, html[data-theme="light"] {
    --bg: #ffffff;
    --surface: #f7f7f5;
    --ink: #14171a;
    --ink-2: #3c4249;
    --muted: #6a7178;
    --accent: #17457f;
    --link: #1b5aa8;
    --rule: #dfdfda;
    --rule-strong: #b9bab5;
    --seg-direct: #184f95;
    --seg-related: #2a78d6;
    --seg-tangential: #86b6ef;
    --c-high: #1f6b45; --c-high-bg: #e3f1e8;
    --c-moderate: #1d5a96; --c-moderate-bg: #e3edf8;
    --c-low: #8a5a00; --c-low-bg: #f8eed9;
    --c-very-low: #9b2c1f; --c-very-low-bg: #f8e4e0;
    color-scheme: light;
  }
  html[data-theme="dark"] {
    --bg: #14150f;
    --surface: #1e1f1c;
    --ink: #f2f1ea;
    --ink-2: #cfcec5;
    --muted: #9d9d94;
    --accent: #9dc4f5;
    --link: #86b6ef;
    --rule: #33342f;
    --rule-strong: #4c4d47;
    --seg-direct: #86b6ef;
    --seg-related: #3987e5;
    --seg-tangential: #184f95;
    --c-high: #8fd6ad; --c-high-bg: #1d3328;
    --c-moderate: #9dc4f5; --c-moderate-bg: #1d2b3d;
    --c-low: #f0c46e; --c-low-bg: #3a3020;
    --c-very-low: #f2a193; --c-very-low-bg: #3d2420;
    color-scheme: dark;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: "Iowan Old Style", "Charter", Georgia, "Times New Roman", serif;
    font-size: 1.02rem;
    line-height: 1.62;
    text-rendering: optimizeLegibility;
    -webkit-font-smoothing: antialiased;
  }
  /* Phone: padded viewport. Desktop: the page uses the window, not a boxed
     column — side padding only. */
  main { max-width: none; width: 100%; margin: 0; padding: 2rem 1.25rem 4rem; }
  /* Full window, readable measure: wide screens centre the article at about
     a broadsheet page rather than running 170-character lines. */
  article { max-width: 68rem; margin: 0 auto; }
  @media (min-width: 1100px) {
    main { padding: 2.5rem 4.5rem 4rem; }
  }
  .sans, .meta-line, .subject-line, .keywords, .di-caption, .fig-legend, .key-points,
  .refs ol, .toolbar, .colophon, table, .meta-label {
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
  }

  .reader-nav { display: flex; flex-wrap: wrap; gap: .25rem 1.25rem; border-block: 1px solid var(--rule); }
  .reader-nav a { display: inline-flex; align-items: center; min-height: 44px; font: 600 .9rem system-ui; color: var(--link); }
  a:focus-visible, button:focus-visible { outline: 2px solid var(--link); outline-offset: 3px; }
  .answer-text, .findings li, .unknowns li { max-width: 60ch; }
  :target { scroll-margin-top: .75rem; }
  @media print { .reader-nav { display: none; } }
  /* ---- masthead ---------------------------------------------------- */
  header.masthead { border-top: 3px solid var(--ink); padding-top: 0.9rem; margin-bottom: 2rem; }
  .article-type {
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.16em;
    text-transform: uppercase; color: var(--accent); margin: 0 0 0.9rem;
  }
  h1 {
    font-size: clamp(1.7rem, 4.2vw, 2.3rem);
    line-height: 1.22; font-weight: 700; letter-spacing: -0.005em;
    margin: 0 0 0.9rem;
  }
  /* Full contrast, body-text size, above the fold. The point of issue #91 is
     that a disclosure in muted 0.78rem type is not a disclosure. */
  .ai-disclosure {
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 0.92rem; font-weight: 600; line-height: 1.45; color: var(--ink);
    margin: 0 0 0.9rem; padding: 0.6rem 0.8rem;
    background: var(--surface); border-left: 3px solid var(--ink);
  }
  .meta-line {
    font-size: 0.78rem; color: var(--muted); margin: 0 0 0.35rem;
    padding-bottom: 0.9rem; border-bottom: 1px solid var(--rule);
  }
  .subject-line { font-size: 0.78rem; color: var(--muted); margin: 0 0 0.9rem; }
  .meta-label {
    font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--muted); margin-right: 0.4rem;
  }

  /* ---- abstract & key points --------------------------------------- */
  .abstract { margin: 0 0 1.2rem; }
  .abstract p { margin: 0; font-size: 1.06rem; line-height: 1.6; color: var(--ink-2); }
  .abstract .run-in-head, .question .run-in-head {
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; color: var(--ink); margin-right: 0.5rem;
  }
  .question { margin: 0 0 1rem; font-size: 1.06rem; line-height: 1.6; color: var(--ink-2); }
  .keywords { font-size: 0.8rem; color: var(--muted); margin: 0 0 2rem; }
  aside.key-points {
    background: var(--surface); border: 1px solid var(--rule);
    border-left: 3px solid var(--accent);
    padding: 1.1rem 1.3rem 1.2rem; margin: 0 0 2.2rem; border-radius: 3px;
  }
  aside.key-points h2 {
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; color: var(--accent); margin: 0 0 0.7rem;
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
  }
  aside.key-points ul { margin: 0; padding-left: 1.1rem; }
  .key-points-note { color: var(--muted); font-size: 0.78rem !important;
                     font-style: italic; margin: 0 0 0.7rem 0 !important; }
  sup.flag { font-size: 0.72em; line-height: 0; vertical-align: super; }
  sup.flag a { color: var(--muted); text-decoration: none; font-weight: 700; }
  aside.key-points li { margin-bottom: 0.5rem; font-size: 0.95rem; line-height: 1.55; }
  aside.key-points li:last-child { margin-bottom: 0; }

  /* ---- briefing: answer, findings, papers --------------------------- */
  section.answer {
    margin: 0 0 1.4rem; padding: 1.15rem 1.3rem 1.1rem;
    border: 1px solid var(--rule-strong); border-radius: 6px; background: var(--surface);
  }
  .answer-label {
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; color: var(--accent); margin: 0 0 0.45rem;
  }
  .answer-text { margin: 0; font-size: 1.08rem; line-height: 1.62; color: var(--ink-2); }
  .answer-text .verdict { color: var(--ink); font-weight: 700; }
  .certainty-row {
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.3rem 0.6rem;
    margin: 0.85rem 0 0; padding-top: 0.75rem; border-top: 1px solid var(--rule);
    font-size: 0.84rem; color: var(--muted);
  }
  span.certainty {
    display: inline-block; white-space: nowrap; vertical-align: 0.08em;
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 0.7rem; font-weight: 700; letter-spacing: 0.03em; line-height: 1.5;
    padding: 0.05rem 0.5rem; border-radius: 999px; margin-left: 0.35rem;
  }
  .certainty-row span.certainty { margin-left: 0; font-size: 0.74rem; }
  .c-high { color: var(--c-high); background: var(--c-high-bg); }
  .c-moderate { color: var(--c-moderate); background: var(--c-moderate-bg); }
  .c-low { color: var(--c-low); background: var(--c-low-bg); }
  .c-very-low { color: var(--c-very-low); background: var(--c-very-low-bg); }
  section.key-points {
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    margin: 0 0 2.2rem;
  }
  section.key-points h2 {
    font-size: 0.75rem; font-weight: 700; letter-spacing: 0.14em;
    text-transform: uppercase; color: var(--accent);
    margin: 0 0 0.8rem; padding-bottom: 0.5rem; border-bottom: 2px solid var(--ink);
  }
  section.key-points ul { margin: 0; padding-left: 1.1rem; }
  section.key-points li { margin-bottom: 0.55rem; font-size: 0.95rem; line-height: 1.55; }
  section.findings.structured ol { list-style: none; counter-reset: finding; margin: 0; padding: 0; }
  li.finding {
    counter-increment: finding; position: relative;
    padding: 0.85rem 0 0.9rem 2.2rem; margin: 0 !important;
    border-bottom: 1px solid var(--rule);
  }
  li.finding:last-child { border-bottom: none; }
  li.finding::before {
    content: counter(finding); position: absolute; left: 0; top: 0.9rem;
    width: 1.45rem; height: 1.45rem; border-radius: 50%;
    background: var(--ink); color: var(--bg);
    font-size: 0.75rem; font-weight: 700; line-height: 1.45rem; text-align: center;
  }
  .finding-claim { margin: 0 0 0.3rem; font-size: 1rem; font-weight: 650; line-height: 1.45; color: var(--ink); }
  .finding-evidence { margin: 0; font-size: 0.92rem; line-height: 1.6; color: var(--ink-2); }
  ol.paper-list { list-style: none; margin: 0; padding: 0; }
  ol.paper-list li {
    display: flex; gap: 0.8rem; align-items: flex-start;
    padding: 0.7rem 0; border-bottom: 1px solid var(--rule); margin: 0;
  }
  ol.paper-list li:last-child { border-bottom: none; }
  .paper-num {
    flex: 0 0 auto; min-width: 1.6rem; text-align: center; text-decoration: none;
    font-size: 0.78rem; font-weight: 700; color: var(--link);
    border: 1px solid var(--rule-strong); border-radius: 4px; padding: 0.05rem 0.3rem;
  }
  .paper-title { margin: 0; font-size: 0.95rem; font-weight: 600; line-height: 1.4; }
  .paper-title a { color: var(--ink); text-decoration: none; }
  .paper-title a:hover { color: var(--link); text-decoration: underline; }
  .paper-meta { margin: 0.1rem 0 0; font-size: 0.8rem; color: var(--muted); }
  .paper-why { margin: 0.3rem 0 0; font-size: 0.88rem; color: var(--ink-2); }

  /* ---- body -------------------------------------------------------- */
  h2 {
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 1.02rem; font-weight: 700; letter-spacing: 0.01em;
    margin: 2.2rem 0 0.7rem; color: var(--ink);
  }
  p { margin: 0 0 1rem; }
  .body-section p + p { text-indent: 1.2em; }
  .run-in { font-weight: 700; font-style: italic; }
  a { color: var(--link); }
  sup.cite { font-size: 0.68em; line-height: 0; font-weight: 600; letter-spacing: 0.02em; }
  sup.cite a { color: var(--link); text-decoration: none; padding: 0 0.02em; }
  sup.cite a:hover { text-decoration: underline; }

  /* ---- display items ----------------------------------------------- */
  .display { margin: 1.8rem 0 2rem; }
  .di-caption {
    font-size: 0.8rem; line-height: 1.5; color: var(--muted); margin: 0.7rem 0 0;
  }
  .di-label { font-weight: 700; color: var(--ink); }
  aside.box {
    background: var(--surface); border: 1px solid var(--rule-strong);
    padding: 1.1rem 1.3rem 1.2rem; border-radius: 3px;
  }
  aside.box .di-caption { margin: 0 0 0.7rem; font-size: 0.92rem; color: var(--ink); }
  aside.box p { font-size: 0.95rem; line-height: 1.55; margin: 0 0 0.6rem; }
  aside.box p:last-child { margin-bottom: 0; }
  .box-cite { color: var(--muted); font-size: 0.85rem !important; }
  .box-note { color: var(--muted); font-size: 0.78rem !important; font-style: italic;
              margin-top: 0.75rem !important; }
  figure.figure { margin: 1.8rem 0 2rem; padding: 1rem 0 0; border-top: 1px solid var(--rule); }
  .fig-svg { width: 100%; max-width: 44rem; height: auto; display: block; }
  .keywords-end { margin-top: -1rem; }
  .fig-grid { stroke: var(--rule); stroke-width: 1; }
  .fig-axis { stroke: var(--rule-strong); stroke-width: 1; }
  .fig-tick { fill: var(--muted); font-size: 11px;
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .fig-value { fill: var(--ink-2); font-size: 11px; font-weight: 600;
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .fig-axis-title { fill: var(--muted); font-size: 11px; letter-spacing: 0.04em;
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .seg-direct { fill: var(--seg-direct); }
  .seg-related { fill: var(--seg-related); }
  .seg-tangential { fill: var(--seg-tangential); }
  .seg-cited { fill: var(--seg-related); }
  .fig-legend {
    display: flex; flex-wrap: wrap; gap: 0.3rem 1.1rem; list-style: none;
    margin: 0.6rem 0 0; padding: 0; font-size: 0.78rem; color: var(--muted);
  }
  .fig-legend li { display: flex; align-items: center; gap: 0.4rem; }
  .swatch {
    display: inline-block; width: 0.68rem; height: 0.68rem; border-radius: 2px;
    margin-right: 0.35rem; vertical-align: -0.05rem;
  }
  .swatch-direct { background: var(--seg-direct); }
  .swatch-related { background: var(--seg-related); }
  .swatch-tangential { background: var(--seg-tangential); }
  .table-scroll { overflow-x: auto; }
  table { width: 100%; min-width: 32rem; border-collapse: collapse; font-size: 0.82rem; }
  tbody td:nth-child(5) { white-space: nowrap; }
  thead th {
    text-align: left; font-weight: 700; color: var(--ink);
    border-top: 1px solid var(--rule-strong); border-bottom: 1px solid var(--rule-strong);
    padding: 0.45rem 0.5rem; white-space: nowrap;
  }
  tbody td { padding: 0.4rem 0.5rem; border-bottom: 1px solid var(--rule); color: var(--ink-2); }
  tbody tr:last-child td { border-bottom: 1px solid var(--rule-strong); }
  .t-num { white-space: nowrap; font-variant-numeric: tabular-nums; }
  .t-venue { color: var(--muted); }

  /* ---- back matter -------------------------------------------------- */
  .back-section { margin-top: 2.2rem; }
  .back-section > h2:first-child, .refs h2 { margin-top: 0; }
  .back-section p { font-size: 0.92rem; line-height: 1.58; color: var(--ink-2); }
  .glossary dl { margin: 0; }
  .gloss-row { display: flex; gap: 0.75rem; padding: 0.4rem 0; border-bottom: 1px solid var(--rule); }
  .gloss-row dt { flex: 0 0 9.5rem; font-weight: 700; font-size: 0.92rem; }
  .gloss-row dd { margin: 0; font-size: 0.92rem; color: var(--ink-2); }
  .gloss-row:last-child { border-bottom: none; }
  .refs { margin-top: 2.4rem; border-top: 2px solid var(--ink); padding-top: 1.1rem; }
  .refs ol { margin: 0; padding-left: 1.5rem; font-size: 0.82rem; line-height: 1.5; }
  .refs li { margin-bottom: 0.55rem; color: var(--ink-2); }
  .refs li:target { background: var(--surface); border-radius: 2px; }
  .refs a { color: var(--link); text-decoration: none; }
  .refs a:hover { text-decoration: underline; }
  .ref-authors { color: var(--ink); }
  .ref-cites { color: var(--muted); }
  footer.colophon {
    margin-top: 2.4rem; padding-top: 1rem; border-top: 1px solid var(--rule);
    font-size: 0.78rem; line-height: 1.55; color: var(--muted);
  }

  /* ---- toolbar ------------------------------------------------------ */
  .toolbar { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 1rem 0 2rem; }
  .tool-btn {
    display: inline-flex; align-items: center; gap: 0.35rem;
    background: transparent; color: var(--ink-2);
    border: 1px solid var(--rule-strong); border-radius: 2px;
    padding: 0.35rem 0.7rem; font-size: 0.78rem; font-weight: 600;
    cursor: pointer; font-family: inherit;
  }
  .tool-btn:hover { border-color: var(--accent); color: var(--accent); }
  .share-toast { font-size: 0.78rem; color: var(--accent); align-self: center; display: none; }

  @media (max-width: 34rem) {
    /* Phones: the number floats beside the claim instead of indenting the
       whole finding, which cost a sixth of a narrow column. */
    li.finding { padding-left: 0; }
    li.finding::before {
      position: static; float: left; margin: 0.12rem 0.55rem 0 0;
    }
    section.answer { padding: 1rem 1rem 0.95rem; }
    .gloss-row { display: block; }
    .gloss-row dt { margin-bottom: 0.15rem; }
    .body-section p + p { text-indent: 0; }
  }
  @media print {
    body { font-size: 10.5pt; background: #fff; color: #000; }
    .toolbar { display: none; }
    a, sup.cite a { color: #000; }
  }
"""


# The three scripted parts of the page, kept out of _TEMPLATE so `standalone`
# can drop them. They are substituted *into* the format call as values, never
# formatted themselves, so their braces are ordinary single braces.
_HEAD_SCRIPT = """<script>
  (function() {
    var saved = localStorage.getItem('articlegen_theme') || 'light';
    var dark = saved === 'dark' || (saved === 'system' && window.matchMedia
      && window.matchMedia('(prefers-color-scheme: dark)').matches);
    document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
  })();
</script>"""

_TOOLBAR = """<div class="toolbar">
      <button class="tool-btn" onclick="shareArticle()">Share</button>
      <button class="tool-btn" onclick="copyArticleLink()">Copy link</button>
      <button class="tool-btn" onclick="toggleArticleTheme()"><span id="themeIcon">&#9789;</span> Theme</button>
      <span id="shareToast" class="share-toast">Link copied</span>
    </div>"""

_FOOT_SCRIPT = """<script>
function shareArticle() {
  if (navigator.share) {
    navigator.share({ title: document.title, url: window.location.href }).catch(function() {});
  } else {
    copyArticleLink();
  }
}
function copyArticleLink() {
  navigator.clipboard.writeText(window.location.href).then(function() {
    var t = document.getElementById('shareToast');
    if (t) {
      t.style.display = 'inline';
      setTimeout(function() { t.style.display = 'none'; }, 2500);
    }
  }).catch(function() {});
}
function toggleArticleTheme() {
  var cur = document.documentElement.getAttribute('data-theme');
  var effective = cur || 'light';
  var next = effective === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('articlegen_theme', next);
  updateArticleThemeIcon();
}
function updateArticleThemeIcon() {
  var icon = document.getElementById('themeIcon');
  if (!icon) return;
  var cur = document.documentElement.getAttribute('data-theme');
  var effective = cur || 'light';
  icon.innerHTML = effective === 'dark' ? '&#9789;' : '&#9788;';
}
document.addEventListener('DOMContentLoaded', updateArticleThemeIcon);
</script>"""

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title}</title>
{head_script}
<style>__STYLE__</style>
</head>
<body>
<main>
  <article>
  <header class="masthead">
    <p class="article-type">{article_type}</p>
    <h1>{title}</h1>
    <p class="ai-disclosure">{disclosure_banner}</p>
    <p class="meta-line">{meta_line}</p>
    {subject_line}

    {lead}
    {reader_nav}
    {toolbar}
  </header>

  {body}

  {methods}

  {assessment}

  {table}

  {glossary}

  <section class="refs">
    <h2 id="references">References</h2>
    <ol>
      {references}
    </ol>
  </section>

  {additional}

  <footer class="colophon">
    {disclaimer}
  </footer>
  </article>
</main>
{foot_script}
</body>
</html>
"""

_INDEX_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evidence briefings</title>
<script>
  (function() {{
    var saved = localStorage.getItem('articlegen_theme') || 'light';
    var dark = saved === 'dark' || (saved === 'system' && window.matchMedia
      && window.matchMedia('(prefers-color-scheme: dark)').matches);
    document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
  }})();
</script>
<style>
  :root, html[data-theme="light"] {{ --bg:#fff; --ink:#14171a; --muted:#6a7178; --accent:#17457f; --link:#1b5aa8; --rule:#dfdfda; --card:#f7f7f5; color-scheme: light; }}
  html[data-theme="dark"] {{ --bg:#14150f; --ink:#f2f1ea; --muted:#9d9d94; --accent:#9dc4f5; --link:#86b6ef; --rule:#33342f; --card:#1e1f1c; color-scheme: dark; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
    font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif; line-height:1.5; }}
  main {{ max-width:clamp(44rem, 72vw, 58rem); margin:0 auto; padding:2.5rem 1.25rem 5rem; }}
  .header-row {{ display:flex; align-items:baseline; justify-content:space-between;
    border-top:3px solid var(--ink); padding-top:0.8rem; margin-bottom:0.3rem; }}
  h1 {{ font-size:1.3rem; margin:0; letter-spacing:-0.01em; }}
  .theme-toggle-btn {{ background:transparent; border:1px solid var(--rule); color:var(--ink);
    border-radius:2px; padding:0.3rem 0.6rem; cursor:pointer; font-size:0.78rem; }}
  .sub {{ color:var(--muted); margin:0 0 2rem; font-size:0.8rem; }}
  ul {{ list-style:none; margin:0; padding:0; }}
  li {{ border-bottom:1px solid var(--rule); padding:0.9rem 0; }}
  li a {{ color:var(--ink); text-decoration:none; font-size:1.02rem; font-weight:600;
    font-family:"Iowan Old Style","Charter",Georgia,serif; }}
  li a:hover {{ color:var(--link); }}
  .meta {{ color:var(--muted); font-size:0.78rem; margin-top:0.3rem; }}
  .meta a {{ color:var(--link); text-decoration:none; }}
  .empty {{ color:var(--muted); }}
  .idx-disclosure {{ font-size:0.92rem; font-weight:600; color:var(--ink);
    background:var(--card); border-left:3px solid var(--ink);
    padding:0.6rem 0.8rem; margin:0 0 1rem; line-height:1.45; }}
</style>
</head>
<body>
<main>
  <div class="header-row">
    <h1>Evidence briefings</h1>
    <button class="theme-toggle-btn" onclick="toggleIndexTheme()"><span id="idxThemeIcon">&#9789;</span> Theme</button>
  </div>
  <p class="idx-disclosure">Every briefing listed here was written by a language
  model from published research. No human author wrote or checked any of them,
  and none has been peer reviewed.</p>
  <p class="sub">{count} briefing(s) · newest first</p>
  <ul>
    {items}
  </ul>
</main>
<script>
function toggleIndexTheme() {{
  var cur = document.documentElement.getAttribute('data-theme');
  var effective = cur || 'light';
  var next = effective === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('articlegen_theme', next);
  updateIndexThemeIcon();
}}
function updateIndexThemeIcon() {{
  var icon = document.getElementById('idxThemeIcon');
  if (!icon) return;
  var cur = document.documentElement.getAttribute('data-theme');
  var effective = cur || 'light';
  icon.innerHTML = effective === 'dark' ? '&#9789;' : '&#9788;';
}}
document.addEventListener('DOMContentLoaded', updateIndexThemeIcon);
</script>
</body>
</html>
"""
