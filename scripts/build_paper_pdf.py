"""Compile paper/main.tex, paper/tables/*.tex, and paper/figures/*.png into an IEEE two-column PDF."""

from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import config

ROMAN_UPPER = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]

MATH_SYMBOLS: dict[str, str] = {
    "longrightarrow": "&rarr;",
    "rightarrow": "&rarr;",
    "leftarrow": "&larr;",
    "tanh": "tanh",
    "min": "min",
    "max": "max",
    "med": "med",
    "exp": "exp",
    "log": "log",
    "approx": "&approx;",
    "times": "&times;",
    "Delta": "&Delta;",
    "alpha": "&alpha;",
    "beta": "&beta;",
    "sigma": "&sigma;",
    "epsilon": "&epsilon;",
    "eta": "&eta;",
    "pi": "&pi;",
    "partial": "&part;",
    "cdot": "&middot;",
    "dots": "&hellip;",
    "le": "&le;",
    "ge": "&ge;",
    "in": "&isin;",
    "to": "&rarr;",
    "pm": "&plusmn;",
    "top": "&#8868;",
    "ell": "&#8467;",
    "left": "",
    "right": "",
}


def find_browser_executable() -> Path:
    """Locate Chrome or Edge executable for headless PDF generation."""
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for name in ("chrome", "google-chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for headless PDF rendering.")


def _load_macros(macros_path: Path) -> dict[str, str]:
    text = macros_path.read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text))


def _expand_macros(text: str, macros: dict[str, str]) -> str:
    if not macros:
        return text
    keys = sorted(macros.keys(), key=len, reverse=True)
    pattern_space = re.compile(r"\\(" + "|".join(re.escape(k) for k in keys) + r")\\ ")
    text = pattern_space.sub(lambda m: macros[m.group(1)] + " ", text)
    pattern_bare = re.compile(r"\\(" + "|".join(re.escape(k) for k in keys) + r")(?![A-Za-z])")
    return pattern_bare.sub(lambda m: macros[m.group(1)], text)


def _extract_braced(text: str, start_brace: int) -> tuple[str, int]:
    depth = 0
    idx = start_brace
    out: list[str] = []
    while idx < len(text):
        ch = text[idx]
        if ch == "{":
            if depth > 0:
                out.append(ch)
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out), idx + 1
            out.append(ch)
        else:
            out.append(ch)
        idx += 1
    return "".join(out), idx


def _replace_command_with_arg(text: str, cmd: str, renderer) -> str:
    needle = f"\\{cmd}{{"
    pos = 0
    parts: list[str] = []
    while True:
        found = text.find(needle, pos)
        if found == -1:
            parts.append(text[pos:])
            break
        parts.append(text[pos:found])
        content, end_idx = _extract_braced(text, found + len(needle) - 1)
        parts.append(renderer(content))
        pos = end_idx
    return "".join(parts)


def _render_math(expr: str) -> str:
    s = expr.strip()
    s = s.replace("\\{", "@@LBRACE@@").replace("\\}", "@@RBRACE@@")
    s = s.replace("\\_", "@@US@@").replace("\\%", "%")
    s = re.sub(r"\\arg\\min_([A-Za-z0-9]+)", r"arg&thinsp;min<sub>\1</sub>", s)
    s = re.sub(r"\\text\{([^{}]*)\}", lambda m: f'<span class="mtext">{html.escape(m.group(1))}</span>', s)
    s = re.sub(r"\\mathbf\{([^{}]*)\}", lambda m: f"<b>{m.group(1)}</b>", s)
    s = re.sub(r"\\mathbb\{R\}", "&#8477;", s)
    s = re.sub(r"\\mathcal\{L\}", "&#8466;", s)
    s = re.sub(r"\\tilde\{([^{}]+)\}", r"\1&#771;", s)
    s = re.sub(r"\\overrightarrow\{([^{}]+)\}", r'<span class="vec-fwd">\1</span>', s)
    s = re.sub(r"\\overleftarrow\{([^{}]+)\}", r'<span class="vec-bwd">\1</span>', s)

    while "\\frac{" in s:
        idx = s.find("\\frac{")
        num, after_num = _extract_braced(s, idx + 5)
        if after_num < len(s) and s[after_num] == "{":
            den, after_den = _extract_braced(s, after_num)
            num_rendered = _render_math(num) if "\\" in num or "_" in num or "^" in num else num
            den_rendered = _render_math(den) if "\\" in den or "_" in den or "^" in den else den
            frac_html = f'<span class="frac"><span class="num">{num_rendered}</span><span class="den">{den_rendered}</span></span>'
            s = s[:idx] + frac_html + s[after_den:]
        else:
            break

    while "\\sqrt{" in s:
        idx = s.find("\\sqrt{")
        inner, end_idx = _extract_braced(s, idx + 5)
        s = s[:idx] + f"&radic;({inner})" + s[end_idx:]

    if "\\begin{cases}" in s:
        def _cases(m: re.Match[str]) -> str:
            body = m.group(1).strip()
            rows = [r.strip() for r in body.split("\\\\") if r.strip()]
            tr_html = []
            for row in rows:
                cols = [c.strip() for c in row.split("&")]
                lhs = _render_math(cols[0].rstrip(",")) if cols else ""
                rhs = _render_math(cols[1]) if len(cols) > 1 else ""
                tr_html.append(f"<tr><td>{lhs},</td><td style='padding-left:8px'>{rhs}</td></tr>")
            return '<span class="cases"><span class="curly">{</span><table class="cases-tbl">' + "".join(tr_html) + "</table></span>"
        s = re.sub(r"\\begin\{cases\}(.*?)\\end\{cases\}", _cases, s, flags=re.DOTALL)

    s = re.sub(
        r"\\sum_\{([^{}]*)\}\^\{([^{}]*)\}",
        r'<span class="sumwrap"><span class="sumtop">\2</span><span class="sumsym">&sum;</span><span class="sumbot">\1</span></span>',
        s,
    )
    s = re.sub(r"\\sum_([A-Za-z0-9]+)", r"&sum;<sub>\1</sub>", s)
    s = s.replace("\\sum", "&sum;").replace("\\|", "&#8741;")
    s = re.sub(r"\\texttt\{([^{}]*)\}", r"<code>\1</code>", s)
    s = s.replace("\\,", "&thinsp;").replace("\\!", "").replace("\\quad", "&emsp;").replace("\\;", "&ensp;")

    for k in sorted(MATH_SYMBOLS.keys(), key=len, reverse=True):
        s = re.sub(rf"\\{k}(?![A-Za-z])", MATH_SYMBOLS[k], s)

    s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("@@LBRACE@@", "{").replace("@@RBRACE@@", "}").replace("@@US@@", "_")
    return f'<span class="math">{s}</span>'


def _latex_inline_to_html(
    text: str,
    macros: dict[str, str],
    refs: dict[str, str],
    cites: dict[str, int],
) -> str:
    text = _expand_macros(text, macros)

    tokens: list[str] = []

    def _stash_value(rendered: str) -> str:
        idx = len(tokens)
        tokens.append(rendered)
        return f"@@TOK{idx}@@"

    text = _replace_command_with_arg(
        text,
        "texttt",
        lambda c: _stash_value(
            "<code>"
            + html.escape(
                c.replace("\\_", "_").replace("\\%", "%").replace("$\\rightarrow$", "\u2192")
            )
            + "</code>"
        ),
    )
    text = _replace_command_with_arg(
        text,
        "url",
        lambda c: _stash_value(f'<span class="url">{html.escape(c)}</span>'),
    )
    text = re.sub(r"\$([^$]+)\$", lambda m: _stash_value(_render_math(m.group(1))), text)

    text = text.replace('\\"', "\u0001")
    text = text.replace('\u0001o', "&ouml;").replace('\u0001u', "&uuml;").replace('\u0001a', "&auml;")
    text = text.replace("{\\ss}", "&szlig;").replace("\\ss", "&szlig;")
    text = text.replace("\\&", "&amp;").replace("\\%", "%").replace("\\_", "_")
    text = text.replace("---", "&mdash;").replace("--", "&ndash;")
    text = text.replace("``", "&ldquo;").replace("''", "&rdquo;")
    text = text.replace("~", "&nbsp;").replace("\\,", "&thinsp;").replace("\\!", "")
    text = re.sub(r"\\ref\{([^}]+)\}", lambda m: refs.get(m.group(1), "?"), text)

    def _cite_rep(m: re.Match[str]) -> str:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        nums = [str(cites[k]) for k in keys if k in cites]
        return "[" + ", ".join(nums) + "]" if nums else "[?]"

    text = re.sub(r"\\cite\{([^}]+)\}", _cite_rep, text)
    text = _replace_command_with_arg(text, "textbf", lambda c: f"<strong>{c}</strong>")
    text = _replace_command_with_arg(text, "textit", lambda c: f"<em>{c}</em>")
    text = _replace_command_with_arg(text, "emph", lambda c: f"<em>{c}</em>")
    text = text.replace("\\ ", " ")
    text = text.replace("\\LaTeX", "LaTeX")

    for _ in range(3):
        for idx, val in enumerate(tokens):
            text = text.replace(f"@@TOK{idx}@@", val)
    return text.strip()


def _parse_tabular(block: str, macros: dict[str, str], refs: dict[str, str], cites: dict[str, int]) -> str:
    m_spec = re.search(r"\\begin\{tabular\}\{([^}]*)\}", block)
    col_spec = m_spec.group(1) if m_spec else ""
    body_start = m_spec.end() if m_spec else 0
    body_end = block.find("\\end{tabular}")
    body = block[body_start:body_end] if body_end != -1 else block[body_start:]

    aligns: list[str] = []
    for ch in col_spec:
        if ch == "r":
            aligns.append("right")
        elif ch == "c":
            aligns.append("center")
        elif ch == "l":
            aligns.append("left")

    raw_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    rows_html: list[str] = []
    in_header = True
    pending_rule = False

    for ln in raw_lines:
        if ln == "\\toprule":
            in_header = True
            continue
        if ln == "\\midrule":
            in_header = False
            pending_rule = True
            continue
        if ln == "\\bottomrule":
            continue
        ln_clean = re.sub(r"\\\\\s*$", "", ln).strip()
        if not ln_clean:
            continue
        cells = [c.strip() for c in ln_clean.split("&")]
        cls = " class=\"toprule-next\"" if pending_rule else ""
        pending_rule = False
        tds: list[str] = []
        tag = "th" if in_header else "td"
        for idx, cell in enumerate(cells):
            al = aligns[idx] if idx < len(aligns) else "left"
            cell_html = _latex_inline_to_html(cell, macros, refs, cites)
            tds.append(f'<{tag} style="text-align:{al}">{cell_html}</{tag}>')
        rows_html.append(f"<tr{cls}>" + "".join(tds) + "</tr>")

    return '<table class="ieee-tbl">' + "".join(rows_html) + "</table>"


def _render_table_env(
    env_body: str,
    table_num_roman: str,
    wide: bool,
    macros: dict[str, str],
    refs: dict[str, str],
    cites: dict[str, int],
) -> str:
    m_cap = re.search(r"\\caption\{", env_body)
    caption_html = ""
    if m_cap:
        cap_raw, _ = _extract_braced(env_body, m_cap.end() - 1)
        caption_html = _latex_inline_to_html(cap_raw, macros, refs, cites)
    tbl_html = _parse_tabular(env_body, macros, refs, cites)
    cls = "ieee-float wide-span" if wide else "ieee-float"
    return (
        f'<div class="{cls}">'
        f'<div class="tbl-caption"><span class="tbl-head">TABLE {table_num_roman}</span><br/>{caption_html}</div>'
        f"{tbl_html}"
        f"</div>"
    )


def _render_figure_env(
    env_body: str,
    fig_num: int,
    wide: bool,
    paper_dir: Path,
    macros: dict[str, str],
    refs: dict[str, str],
    cites: dict[str, int],
) -> str:
    m_cap = re.search(r"\\caption\{", env_body)
    caption_html = ""
    if m_cap:
        cap_raw, _ = _extract_braced(env_body, m_cap.end() - 1)
        caption_html = _latex_inline_to_html(cap_raw, macros, refs, cites)

    m_img = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", env_body)
    if m_img:
        rel = Path(m_img.group(1))
        png_path = paper_dir / rel.with_suffix(".png")
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        content_html = f'<img class="fig-img" src="data:image/png;base64,{b64}" alt="Figure {fig_num}"/>'
    else:
        t_seq = macros.get("HybridSeqLen", "4")
        content_html = (
            '<div class="pipeline-box">'
            f"<b>[ Input Video / Image ]</b> &rarr; "
            f"<b>[ Keyframe Sampling (T=16 / CPU T={t_seq}) ]</b> &rarr; "
            f"<b>[ MTCNN 5-pt Align (299&times;299) ]</b> &rarr; "
            f"<b>[ 2D-FFT High-Pass (r<sub>ratio</sub>=0.15) ]</b><br/>"
            f"&rarr; <b>[ 4-Ch XceptionNet Backbone ]</b> &rarr; "
            f"<b>[ 2-Layer Bi-LSTM + Additive Attention ]</b> &rarr; "
            f"<b>[ Dropout(0.4) + Linear(512&rarr;1) ]</b> &rarr; "
            f"<b>[ P(Fake) + Grad-CAM ]</b>"
            "</div>"
        )

    cls = "ieee-float wide-span" if wide else "ieee-float"
    return (
        f'<div class="{cls}">'
        f"{content_html}"
        f'<div class="fig-caption">Fig. {fig_num}. {caption_html}</div>'
        f"</div>"
    )


def _expand_table_inputs(body: str, paper_dir: Path) -> str:
    def _sub(m: re.Match[str]) -> str:
        rel = m.group(1)
        if rel == "tables/generated_macros.tex":
            return ""
        p = paper_dir / rel
        return p.read_text(encoding="utf-8") if p.is_file() else ""

    return re.sub(r"\\input\{([^}]+)\}", _sub, body)


def _precompute_refs_and_cites(expanded_body: str) -> tuple[dict[str, str], dict[str, int]]:
    cites: dict[str, int] = {}
    bib_idx = 1
    for m in re.finditer(r"\\bibitem\{([^}]+)\}", expanded_body):
        cites[m.group(1).strip()] = bib_idx
        bib_idx += 1

    refs: dict[str, str] = {}
    tbl_idx = 0
    fig_idx = 0
    eq_idx = 0

    env_pattern = re.compile(
        r"\\begin\{(table\*?|figure\*?|equation|align)\}(.*?)\\end\{\1\}",
        flags=re.DOTALL,
    )
    for m in env_pattern.finditer(expanded_body):
        env = m.group(1)
        content = m.group(2)
        if env.startswith("table"):
            tbl_idx += 1
            for lm in re.finditer(r"\\label\{([^}]+)\}", content):
                refs[lm.group(1)] = ROMAN_UPPER[tbl_idx - 1]
        elif env.startswith("figure"):
            fig_idx += 1
            for lm in re.finditer(r"\\label\{([^}]+)\}", content):
                refs[lm.group(1)] = str(fig_idx)
        elif env in {"equation", "align"}:
            if env == "align":
                lines = [ln for ln in content.split("\\\\") if ln.strip()]
                for _ in lines:
                    eq_idx += 1
            else:
                eq_idx += 1
            for lm in re.finditer(r"\\label\{([^}]+)\}", content):
                refs[lm.group(1)] = str(eq_idx)

    return refs, cites


def build_html_from_main_tex(paper_dir: Path) -> str:
    """Parse paper/main.tex and tables/figures into an IEEE conference print HTML string."""
    main_tex = (paper_dir / "main.tex").read_text(encoding="utf-8")
    macros = _load_macros(paper_dir / "tables" / "generated_macros.tex")

    doc_start = main_tex.find("\\begin{document}")
    doc_end = main_tex.find("\\end{document}")
    doc_body = main_tex[doc_start + len("\\begin{document}") : doc_end]
    expanded = _expand_table_inputs(doc_body, paper_dir)
    refs, cites = _precompute_refs_and_cites(expanded)

    m_title = re.search(r"\\title\{", expanded)
    title_raw, _ = _extract_braced(expanded, m_title.end() - 1)
    title_html = _latex_inline_to_html(title_raw, macros, refs, cites)

    m_auth = re.search(r"\\author\{", expanded)
    auth_raw, _ = _extract_braced(expanded, m_auth.end() - 1)
    author_cards: list[str] = []
    for block in auth_raw.split("\\and"):
        name_m = re.search(r"\\IEEEauthorblockN\{([^}]+)\}", block)
        aff_m = re.search(r"\\IEEEauthorblockA\{", block)
        name_str = name_m.group(1).strip() if name_m else ""
        aff_str = ""
        if aff_m:
            aff_raw, _ = _extract_braced(block, aff_m.end() - 1)
            aff_lines = [_latex_inline_to_html(ln.strip(), macros, refs, cites) for ln in aff_raw.split("\\\\")]
            aff_str = "<br/>".join(aff_lines)
        author_cards.append(f'<div class="author-card"><div class="auth-name">{name_str}</div><div class="auth-aff">{aff_str}</div></div>')

    after_mk = expanded[expanded.find("\\maketitle") + len("\\maketitle") :]
    bib_pos = after_mk.find("\\begin{thebibliography}")
    body_section = after_mk[:bib_pos]
    bib_section = after_mk[bib_pos:]

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body_section, flags=re.DOTALL)
    abs_html = _latex_inline_to_html(m_abs.group(1), macros, refs, cites) if m_abs else ""

    m_kw = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", body_section, flags=re.DOTALL)
    kw_html = _latex_inline_to_html(m_kw.group(1), macros, refs, cites) if m_kw else ""

    rest_start = m_kw.end() if m_kw else (m_abs.end() if m_abs else 0)
    rest = body_section[rest_start:]

    col_blocks: list[str] = [
        f'<p class="abstract"><b><i>Abstract</i>&mdash;{abs_html}</b></p>',
        f'<p class="keywords"><b><i>Index Terms</i>&mdash;{kw_html}</b></p>',
    ]

    sec_idx = 0
    sub_idx = 0
    tbl_idx = 0
    fig_idx = 0
    eq_idx = 0

    token_re = re.compile(
        r"(\\begin\{(?:table\*?|figure\*?|equation|align|itemize|enumerate)\}.*?\\end\{(?:table\*?|figure\*?|equation|align|itemize|enumerate)\})"
        r"|(\\section\*?\{[^}]+\})"
        r"|(\\subsection\{[^}]+\})",
        flags=re.DOTALL,
    )

    def _emit_paragraphs(chunk: str) -> None:
        for para in re.split(r"\n\s*\n", chunk.strip()):
            p = para.strip()
            if not p:
                continue
            html_p = _latex_inline_to_html(p, macros, refs, cites)
            if html_p:
                col_blocks.append(f"<p>{html_p}</p>")

    pos = 0
    for m in token_re.finditer(rest):
        if m.start() > pos:
            _emit_paragraphs(rest[pos : m.start()])
        pos = m.end()
        tok = m.group(0)

        if tok.startswith("\\section*"):
            sec_title = re.search(r"\\section\*\{([^}]+)\}", tok).group(1)
            col_blocks.append(f'<h2 class="sec-head">{_latex_inline_to_html(sec_title, macros, refs, cites)}</h2>')
        elif tok.startswith("\\section"):
            sec_idx += 1
            sub_idx = 0
            sec_title = re.search(r"\\section\{([^}]+)\}", tok).group(1)
            col_blocks.append(
                f'<h2 class="sec-head">{ROMAN_UPPER[sec_idx - 1]}. {_latex_inline_to_html(sec_title.upper(), macros, refs, cites)}</h2>'
            )
        elif tok.startswith("\\subsection"):
            sub_idx += 1
            sub_letter = chr(ord("A") + sub_idx - 1)
            sub_title = re.search(r"\\subsection\{([^}]+)\}", tok).group(1)
            col_blocks.append(
                f'<h3 class="sub-head">{sub_letter}. {_latex_inline_to_html(sub_title, macros, refs, cites)}</h3>'
            )
        elif tok.startswith("\\begin{table"):
            wide = tok.startswith("\\begin{table*")
            tbl_idx += 1
            inner = re.sub(r"^\\begin\{table\*?\}(?:\[[^\]]*\])?", "", tok)
            inner = re.sub(r"\\end\{table\*?\}$", "", inner)
            col_blocks.append(_render_table_env(inner, ROMAN_UPPER[tbl_idx - 1], wide, macros, refs, cites))
        elif tok.startswith("\\begin{figure"):
            wide = tok.startswith("\\begin{figure*")
            fig_idx += 1
            inner = re.sub(r"^\\begin\{figure\*?\}(?:\[[^\]]*\])?", "", tok)
            inner = re.sub(r"\\end\{figure\*?\}$", "", inner)
            col_blocks.append(_render_figure_env(inner, fig_idx, wide, paper_dir, macros, refs, cites))
        elif tok.startswith("\\begin{equation}"):
            eq_idx += 1
            inner = tok[len("\\begin{equation}") : -len("\\end{equation}")].strip()
            col_blocks.append(
                f'<div class="eq-row"><div class="eq-expr">{_render_math(inner)}</div><div class="eq-num">({eq_idx})</div></div>'
            )
        elif tok.startswith("\\begin{align}"):
            inner = tok[len("\\begin{align}") : -len("\\end{align}")].strip()
            for ln in [x.strip() for x in inner.split("\\\\") if x.strip()]:
                eq_idx += 1
                ln_clean = ln.replace("&=", "=")
                col_blocks.append(
                    f'<div class="eq-row"><div class="eq-expr">{_render_math(ln_clean)}</div><div class="eq-num">({eq_idx})</div></div>'
                )
        elif tok.startswith("\\begin{itemize}") or tok.startswith("\\begin{enumerate}"):
            ordered = tok.startswith("\\begin{enumerate}")
            tag = "ol" if ordered else "ul"
            inner = re.sub(r"^\\begin\{(?:itemize|enumerate)\}", "", tok)
            inner = re.sub(r"\\end\{(?:itemize|enumerate)\}$", "", inner)
            items = [it.strip() for it in re.split(r"\\item\s+", inner) if it.strip()]
            lis = [f"<li>{_latex_inline_to_html(it, macros, refs, cites)}</li>" for it in items]
            col_blocks.append(f'<{tag} class="ieee-list">' + "".join(lis) + f"</{tag}>")

    if pos < len(rest):
        _emit_paragraphs(rest[pos:])

    bib_items: list[str] = []
    for bm in re.finditer(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\\end\{thebibliography\})", bib_section, flags=re.DOTALL):
        key = bm.group(1).strip()
        num = cites[key]
        entry_html = _latex_inline_to_html(bm.group(2).strip(), macros, refs, cites)
        bib_items.append(f'<div class="bib-item"><span class="bib-num">[{num}]</span><span>{entry_html}</span></div>')

    col_blocks.append('<h2 class="sec-head">REFERENCES</h2>')
    col_blocks.append('<div class="bib-list">' + "".join(bib_items) + "</div>")

    css = """
    @page {
        size: letter;
        margin: 0.58in 0.54in 0.62in 0.54in;
    }
    * { box-sizing: border-box; }
    body {
        margin: 0;
        padding: 0;
        font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
        font-size: 9.0pt;
        line-height: 1.17;
        color: #111111;
    }
    .paper-header {
        text-align: center;
        margin-bottom: 9pt;
    }
    .paper-title {
        font-size: 20.5pt;
        font-weight: normal;
        line-height: 1.14;
        margin: 0 0 8pt 0;
    }
    .author-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6pt 18pt;
        margin-bottom: 9pt;
    }
    .author-card {
        font-size: 9.2pt;
        line-height: 1.18;
    }
    .auth-name { font-size: 10pt; margin-bottom: 1pt; }
    .auth-aff { font-size: 8.8pt; }
    .columns {
        column-count: 2;
        column-gap: 0.22in;
        column-fill: balance;
    }
    p {
        margin: 0 0 3.8pt 0;
        text-align: justify;
        text-align-last: left;
        text-indent: 1em;
    }
    p.abstract, p.keywords {
        text-indent: 1em;
        font-size: 8.5pt;
        line-height: 1.16;
        margin-bottom: 4.5pt;
    }
    h2.sec-head {
        font-size: 9.5pt;
        font-weight: normal;
        text-align: center;
        letter-spacing: 0.3px;
        margin: 7.5pt 0 3.5pt 0;
        break-after: avoid;
    }
    h3.sub-head {
        font-size: 9.1pt;
        font-style: italic;
        font-weight: normal;
        margin: 5.5pt 0 2.5pt 0;
        break-after: avoid;
    }
    .ieee-list {
        margin: 2pt 0 4.5pt 0;
        padding-left: 14pt;
        text-align: justify;
    }
    .ieee-list li {
        margin-bottom: 2pt;
    }
    code {
        font-family: "Consolas", "Courier New", monospace;
        font-size: 7.8pt;
        overflow-wrap: break-word;
        word-break: normal;
    }
    .url {
        font-family: "Consolas", "Courier New", monospace;
        font-size: 7.8pt;
        overflow-wrap: anywhere;
        word-break: break-all;
    }
    .math {
        font-family: "Cambria Math", "Times New Roman", serif;
    }
    .vec-fwd, .vec-bwd {
        display: inline-block;
        position: relative;
        font-weight: bold;
        padding-top: 2px;
    }
    .vec-fwd::before {
        content: "\\2192";
        position: absolute;
        top: -0.62em;
        left: 0;
        right: 0;
        text-align: center;
        font-size: 0.72em;
        font-weight: normal;
    }
    .vec-bwd::before {
        content: "\\2190";
        position: absolute;
        top: -0.62em;
        left: 0;
        right: 0;
        text-align: center;
        font-size: 0.72em;
        font-weight: normal;
    }
    .frac {
        display: inline-flex;
        flex-direction: column;
        vertical-align: middle;
        text-align: center;
        font-size: 0.84em;
        margin: 0 2px;
    }
    .frac .num { border-bottom: 0.75px solid #111; padding: 0 2px; }
    .frac .den { padding: 0 2px; }
    .sumwrap {
        display: inline-flex;
        flex-direction: column;
        align-items: center;
        vertical-align: middle;
        line-height: 0.98;
        margin: 0 2px;
    }
    .sumtop, .sumbot { font-size: 0.66em; }
    .sumsym { font-size: 1.1em; }
    .cases { display: inline-flex; align-items: center; }
    .curly { font-size: 2.1em; font-weight: 100; line-height: 1; margin-right: 2px; }
    .cases-tbl { border-collapse: collapse; font-size: 0.9em; }
    .eq-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 4pt 0;
        break-inside: avoid;
    }
    .eq-expr { flex: 1; text-align: center; font-size: 8.8pt; }
    .eq-num { width: 24pt; text-align: right; font-size: 8.8pt; }
    .ieee-float {
        break-inside: avoid;
        margin: 5.5pt 0 7pt 0;
    }
    .wide-span {
        column-span: all;
        margin: 6pt 0 8pt 0;
    }
    .tbl-caption {
        text-align: center;
        font-size: 8.1pt;
        line-height: 1.16;
        margin-bottom: 3pt;
    }
    .tbl-head {
        font-variant: small-caps;
        letter-spacing: 0.4px;
    }
    .ieee-tbl {
        width: 100%;
        border-collapse: collapse;
        font-size: 7.4pt;
        line-height: 1.15;
        border-top: 1.2px solid #111;
        border-bottom: 1.2px solid #111;
    }
    .ieee-tbl th {
        padding: 2.5pt 3pt;
        border-bottom: 0.8px solid #111;
        font-weight: bold;
    }
    .ieee-tbl td {
        padding: 2pt 3pt;
        vertical-align: top;
    }
    .ieee-tbl tr.toprule-next td {
        border-top: 0.7px solid #666;
        padding-top: 2.5pt;
    }
    .fig-img {
        display: block;
        width: 84%;
        margin: 0 auto;
        height: auto;
        border: 0.5px solid #d5dbe3;
    }
    .wide-span .fig-img {
        width: 78%;
        margin: 0 auto;
    }
    .fig-caption {
        font-size: 8.1pt;
        line-height: 1.16;
        margin-top: 3pt;
        text-align: justify;
    }
    .pipeline-box {
        border: 1px solid #222;
        padding: 6pt 9pt;
        text-align: center;
        font-size: 8.1pt;
        line-height: 1.32;
        background: #fafbfc;
    }
    .bib-list {
        font-size: 7.7pt;
        line-height: 1.14;
    }
    .bib-item {
        display: flex;
        align-items: flex-start;
        margin-bottom: 2.6pt;
        text-align: justify;
    }
    .bib-num {
        min-width: 18pt;
        flex-shrink: 0;
    }
    """

    html_doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title_raw)}</title>"
        f"<style>{css}</style></head><body>"
        '<div class="paper-header">'
        f'<h1 class="paper-title">{title_html}</h1>'
        f'<div class="author-grid">{"".join(author_cards)}</div>'
        "</div>"
        f'<div class="columns">{"".join(col_blocks)}</div>'
        "</body></html>"
    )
    return html_doc


def compile_paper_pdf(
    *,
    paper_dir: Path = config.BASE_DIR / "paper",
    output_paths: tuple[Path, ...] = (
        config.BASE_DIR / "DeepFake_Detection_Paper.pdf",
        config.BASE_DIR / "paper" / "DeepFake_Detection_Paper.pdf",
    ),
) -> list[Path]:
    """Render HTML from paper/main.tex and compile to PDF via headless Chromium."""
    browser = find_browser_executable()
    html_content = build_html_from_main_tex(paper_dir)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        html_path = tmp_dir / "paper.html"
        pdf_tmp = tmp_dir / "paper.pdf"
        html_path.write_text(html_content, encoding="utf-8")

        profile_dir = tmp_dir / "chrome_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_tmp}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
        if not pdf_tmp.is_file() or pdf_tmp.stat().st_size == 0:
            raise RuntimeError("Headless browser failed to produce a non-empty PDF.")

        written: list[Path] = []
        for dest in output_paths:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pdf_tmp, dest)
            written.append(dest)
        return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build updated IEEE DeepFake_Detection_Paper.pdf from paper/main.tex.")
    parser.add_argument("--paper-dir", type=Path, default=config.BASE_DIR / "paper")
    parser.add_argument(
        "--output",
        type=Path,
        action="append",
        default=None,
    )
    args = parser.parse_args(argv)
    outputs = tuple(args.output) if args.output else (
        config.BASE_DIR / "DeepFake_Detection_Paper.pdf",
        args.paper_dir / "DeepFake_Detection_Paper.pdf",
    )
    written = compile_paper_pdf(paper_dir=args.paper_dir, output_paths=outputs)
    for p in written:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
