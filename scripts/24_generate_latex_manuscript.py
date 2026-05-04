from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_MD = ROOT / "manuscript/full_manuscript_draft.md"
SUPPLEMENT_MD = ROOT / "manuscript/supplementary_materials_tier1.md"
LATEX_DIR = ROOT / "manuscript/latex"
FIGURE_DIR = ROOT / "results/figures/submission"


FIGURE_FILES = {
    "Figure 1": "Figure1_workflow_and_signature.pdf",
    "Figure 2": "Figure2_discovery_TMS.pdf",
    "Figure 3": "Figure3_external_validation.pdf",
    "Figure 4": "Figure4_single_cell_localization.pdf",
    "Figure 5": "Figure5_mechanism_and_classical.pdf",
}


UNICODE_REPLACEMENTS = {
    "≤": r"$\leq$",
    "≥": r"$\geq$",
    "±": r"$\pm$",
    "≈": r"$\approx$",
    "×": r"$\times$",
    "−": r"$-$",
    "ρ": r"$\rho$",
    "δ": r"$\delta$",
    "α": r"$\alpha$",
    "∈": r"$\in$",
    "→": r"$\rightarrow$",
    "✓": r"\checkmark{}",
    "✗": r"$\times$",
    "₁": r"$_1$",
    "₂": r"$_2$",
    "₃": r"$_3$",
    "₄": r"$_4$",
    "₅": r"$_5$",
    "₆": r"$_6$",
    "₇": r"$_7$",
    "₈": r"$_8$",
    "₉": r"$_9$",
    "₀": r"$_0$",
    "₂": r"$_2$",
    "₁": r"$_1$",
    "₂": r"$_2$",
    "₃": r"$_3$",
    "₄": r"$_4$",
    "₅": r"$_5$",
    "₆": r"$_6$",
    "₇": r"$_7$",
    "₈": r"$_8$",
    "₉": r"$_9$",
    "₀": r"$_0$",
}


def latex_escape(text: str) -> str:
    placeholders: dict[str, str] = {}

    def hold(value: str) -> str:
        key = f"@@PLACEHOLDER{len(placeholders)}@@"
        placeholders[key] = value
        return key

    # Preserve inline code before escaping.
    text = re.sub(r"`([^`]+)`", lambda m: hold(r"\texttt{" + escape_latex_raw(m.group(1)) + "}"), text)
    text = re.sub(r"<sup>(.*?)</sup>", lambda m: hold(r"\textsuperscript{" + escape_latex_raw(m.group(1)) + "}"), text)

    for old, new in UNICODE_REPLACEMENTS.items():
        text = text.replace(old, hold(new))

    text = escape_latex_raw(text)

    # Markdown emphasis after escaping.
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"\*(.+?)\*", r"\\textit{\1}", text)

    # Common scientific notation cleanup.
    text = re.sub(r"(\d+(?:\.\d+)?)e\\-([0-9]+)", r"\1$\\times 10^{-\2}$", text)
    text = re.sub(r"(\d+(?:\.\d+)?)e\\\+([0-9]+)", r"\1$\\times 10^{\2}$", text)

    for key, value in placeholders.items():
        text = text.replace(escape_latex_raw(key), value)
        text = text.replace(key, value)
    return text


def escape_latex_raw(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def convert_inline_markup(text: str) -> str:
    text = text.strip()
    return latex_escape(text)


def table_to_latex(lines: list[str]) -> list[str]:
    rows = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return []
    ncols = max(len(r) for r in rows)
    spec = " ".join(["p{0.18\\linewidth}"] * ncols)
    out = [r"\begin{center}", r"\small", rf"\begin{{longtable}}{{{spec}}}", r"\toprule"]
    for i, row in enumerate(rows):
        row = row + [""] * (ncols - len(row))
        out.append(" & ".join(convert_inline_markup(c) for c in row) + r" \\")
        out.append(r"\midrule" if i == 0 else "")
    out.extend([r"\bottomrule", r"\end{longtable}", r"\normalsize", r"\end{center}"])
    return [line for line in out if line != ""]


def collect_table(lines: list[str], start: int) -> tuple[list[str], int]:
    table = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|"):
        table.append(lines[i])
        i += 1
    return table, i


def extract_front_matter(markdown: str) -> tuple[str, str, str, list[str]]:
    lines = markdown.splitlines()
    title = lines[0].lstrip("# ").strip()
    author = "Guangze Pan"
    affiliation = "City University of Hong Kong, Hong Kong SAR, China"
    email = "gzpan2-c@my.cityu.edu.hk"
    return title, author, affiliation, [email]


def preamble(title: str, author: str, affiliation: str, emails: list[str], supplement: bool = False) -> str:
    label = "Supplementary Materials" if supplement else "Main Manuscript"
    email_line = ", ".join(rf"\href{{mailto:{e}}}{{{e}}}" for e in emails)
    return rf"""\documentclass[12pt,a4paper]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{fontspec}}
\usepackage{{setspace}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{float}}
\usepackage{{amsmath,amssymb}}
\usepackage{{hyperref}}
\usepackage{{xurl}}
\usepackage{{caption}}
\usepackage{{enumitem}}
\usepackage{{pifont}}
\hypersetup{{colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue,breaklinks=true}}
\doublespacing
\setlength{{\parindent}}{{0.5in}}
\setlength{{\parskip}}{{0.2em}}
\newcommand{{\keywordsline}}[1]{{\noindent\textit{{Keywords}}: #1}}
\title{{{latex_escape(title)}}}
\author{{{latex_escape(author)}\\{latex_escape(affiliation)}\\{email_line}}}
\date{{{label}}}
\begin{{document}}
\maketitle
"""


def convert_markdown_body(markdown: str, include_figures: bool = True) -> str:
    lines = markdown.splitlines()
    out: list[str] = []
    in_abstract = False
    in_references = False
    in_figure_legends = False
    skip_front = True
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if skip_front:
            if stripped == "## Abstract":
                skip_front = False
            else:
                i += 1
                continue

        if stripped.startswith("|"):
            table, new_i = collect_table(lines, i)
            out.extend(table_to_latex(table))
            i = new_i
            continue

        if stripped == "":
            out.append("")
            i += 1
            continue

        if stripped == "## Abstract":
            out.append(r"\begin{abstract}")
            in_abstract = True
            i += 1
            continue
        if stripped == "## Keywords":
            if in_abstract:
                out.append(r"\end{abstract}")
                in_abstract = False
            # Next nonempty line is handled normally.
            i += 1
            continue

        if stripped.startswith("# References"):
            if in_abstract:
                out.append(r"\end{abstract}")
                in_abstract = False
            in_references = True
            out.append(r"\newpage")
            out.append(r"\section*{References}")
            i += 1
            continue

        if stripped == "# Figure legends":
            in_figure_legends = True
            out.append(r"\newpage")
            out.append(r"\section*{Figures}")
            i += 1
            continue

        fig_match = re.match(r"## (Figure [1-5])\.\s*(.+)", stripped)
        if in_figure_legends and include_figures and fig_match:
            fig_label, caption_title = fig_match.groups()
            caption_lines = []
            j = i + 1
            while j < len(lines):
                nxt = lines[j].strip()
                if nxt.startswith("## Figure ") or nxt.startswith("# References"):
                    break
                if nxt:
                    caption_lines.append(nxt)
                j += 1
            fig_file = FIGURE_FILES.get(fig_label)
            if fig_file:
                fig_path = Path("../../results/figures/submission") / fig_file
                caption = convert_inline_markup(caption_title + ". " + " ".join(caption_lines))
                out.extend(
                    [
                        r"\begin{figure}[H]",
                        r"\centering",
                        rf"\includegraphics[width=0.95\linewidth]{{{fig_path.as_posix()}}}",
                        rf"\caption{{{caption}}}",
                        rf"\label{{fig:{fig_label.lower().replace(' ', '')}}}",
                        r"\end{figure}",
                        "",
                    ]
                )
            i = j
            continue

        if stripped.startswith("# "):
            out.append(r"\section{" + convert_inline_markup(stripped[2:]) + "}")
        elif stripped.startswith("## "):
            if in_abstract:
                out.append(r"\end{abstract}")
                in_abstract = False
            if in_references:
                out.append(r"\subsection*{" + convert_inline_markup(stripped[3:]) + "}")
            else:
                out.append(r"\subsection{" + convert_inline_markup(stripped[3:]) + "}")
        elif stripped.startswith("### "):
            out.append(r"\subsubsection{" + convert_inline_markup(stripped[4:]) + "}")
        elif stripped.startswith("- "):
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(lines[i].strip()[2:])
                i += 1
            out.append(r"\begin{itemize}[leftmargin=*]")
            for item in items:
                out.append(r"\item " + convert_inline_markup(item))
            out.append(r"\end{itemize}")
            continue
        elif re.match(r"^\d+\. ", stripped):
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i].strip()):
                items.append(re.sub(r"^\d+\. ", "", lines[i].strip()))
                i += 1
            out.append(r"\begin{enumerate}[leftmargin=*]")
            for item in items:
                out.append(r"\item " + convert_inline_markup(item))
            out.append(r"\end{enumerate}")
            continue
        elif in_abstract and stripped.startswith("**"):
            # Preserve structured abstract labels.
            out.append(convert_inline_markup(stripped) + r"\\")
        elif not in_figure_legends:
            if stripped.startswith("asthma,"):
                out.append(r"\keywordsline{" + convert_inline_markup(stripped) + "}")
            else:
                out.append(convert_inline_markup(stripped))
        elif in_references:
            out.append(convert_inline_markup(stripped))

        i += 1

    if in_abstract:
        out.append(r"\end{abstract}")
    return "\n".join(out)


def convert_supplement(markdown: str) -> str:
    lines = markdown.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("|"):
            table, new_i = collect_table(lines, i)
            out.extend(table_to_latex(table))
            i = new_i
            continue
        if stripped == "":
            out.append("")
        elif stripped.startswith("# "):
            out.append(r"\section*{" + convert_inline_markup(stripped[2:]) + "}")
        elif stripped.startswith("## "):
            out.append(r"\subsection*{" + convert_inline_markup(stripped[3:]) + "}")
        elif stripped.startswith("### "):
            out.append(r"\subsubsection*{" + convert_inline_markup(stripped[4:]) + "}")
        else:
            out.append(convert_inline_markup(stripped))
        i += 1
    return "\n".join(out)


def main() -> None:
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    manuscript_md = MANUSCRIPT_MD.read_text(encoding="utf-8")
    supplement_md = SUPPLEMENT_MD.read_text(encoding="utf-8")

    title, author, affiliation, emails = extract_front_matter(manuscript_md)
    main_tex = preamble(title, author, affiliation, emails) + convert_markdown_body(manuscript_md) + "\n\\end{document}\n"
    supp_title = "Supplementary Materials for " + title
    supp_tex = preamble(supp_title, author, affiliation, emails, supplement=True) + convert_supplement(supplement_md) + "\n\\end{document}\n"

    (LATEX_DIR / "tms_manuscript.tex").write_text(main_tex, encoding="utf-8")
    (LATEX_DIR / "tms_supplementary_materials.tex").write_text(supp_tex, encoding="utf-8")

    print(f"Wrote {LATEX_DIR / 'tms_manuscript.tex'}")
    print(f"Wrote {LATEX_DIR / 'tms_supplementary_materials.tex'}")


if __name__ == "__main__":
    main()
