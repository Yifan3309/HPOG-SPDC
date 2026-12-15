# Agent Notes

## LaTeX build (WSL + Windows TeX Live)

The paper lives in `paper_workspace/paper/`. TeX Live is installed on the
Windows host and must be invoked through WSL interop; `pdflatex` is not on PATH
inside Linux.

- Windows install: `D:\texlive\2026\bin\windows`
- WSL path: `/mnt/d/texlive/2026/bin/windows`
- Main paper entry point: `paper_workspace/paper/main.tex`
- Main paper output: `paper_workspace/paper/main.pdf`
- Supporting material entry point: `paper_workspace/paper/supporting_material.tex`
- Supporting material output: `paper_workspace/paper/supporting_material.pdf`

Preferred build:

```bash
cd /home/fan/serverless_exp/paper_workspace/paper
/mnt/d/texlive/2026/bin/windows/latexmk.exe -pdf -interaction=nonstopmode main.tex
/mnt/d/texlive/2026/bin/windows/latexmk.exe -pdf -interaction=nonstopmode supporting_material.tex
```

Manual build, if `latexmk` misbehaves:

```bash
cd /home/fan/serverless_exp/paper_workspace/paper
/mnt/d/texlive/2026/bin/windows/pdflatex.exe -interaction=nonstopmode -halt-on-error main.tex
/mnt/d/texlive/2026/bin/windows/bibtex.exe main
/mnt/d/texlive/2026/bin/windows/pdflatex.exe -interaction=nonstopmode -halt-on-error main.tex
/mnt/d/texlive/2026/bin/windows/pdflatex.exe -interaction=nonstopmode -halt-on-error main.tex
```

Check the final log:

```bash
cd /home/fan/serverless_exp/paper_workspace/paper
grep -nE "Warning|Error|Overfull|Underfull|undefined|Citation" main.log supporting_material.log
```

Notes:

- `main.tex` and section files carry `% !TEX root = ../main.tex` so VS Code
  resolves cross-file labels against `main.tex`, not individual section files.
- `supporting_material.tex` is standalone, uses one-column layout, and has its
  own S-prefixed numbering; the main paper no longer contains an appendix.
- Keep `main.tex` at `% !TEX program = pdflatex`.
- Build twice after label edits; run BibTeX after adding/changing `refs.bib`.
- `\raggedbottom` is set in `main.tex` to avoid spurious underfull-vbox warnings
  in this short draft. Revisit for the final IEEE layout.
