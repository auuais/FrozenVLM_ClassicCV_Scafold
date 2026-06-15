# IEEE LaTeX package — "Read, Don't Measure"

Self-contained IEEE conference paper (`IEEEtran`, two-column).

```
paper_latex/
├── main.tex          # the paper
├── references.bib    # ~30 references (BibTeX)
├── figures/          # all figures (PNG) + cbnu_logo.png
└── README.md
```

## Build on Overleaf (easiest)
1. New Project → Upload Project → zip this `paper_latex/` folder and upload.
2. Menu → Compiler: **pdfLaTeX**. Main document: `main.tex`.
3. Recompile. (Overleaf runs bibtex automatically.)

## Build locally
Requires a TeX distribution (TeX Live / MiKTeX) with `IEEEtran`.
```bash
pdflatex main
bibtex   main
pdflatex main
pdflatex main      # twice more to resolve refs/citations
```
or simply: `latexmk -pdf main.tex`

### Local bootstrap on this machine
This folder now includes a repo-local Tectonic bootstrap for Windows:
```powershell
powershell -ExecutionPolicy Bypass -File .\build_pdf.ps1
```
It downloads a pinned Tectonic binary into `paper_latex/.tools/`, keeps its package cache in
`paper_latex/.tectonic-cache/`, and builds `main.pdf` without needing a system-wide TeX install.

## Notes
- **Authors:** Muhammad Awais; Youngbae Hwang (advisor). Edit the `\author{...}` block in `main.tex` to adjust spelling/affiliation order.
- **University logo:** `figures/cbnu_logo.png` is a **placeholder** roundel. Replace it with the official Chungbuk National University logo (same filename) if you want it on the title; it is not auto-placed in the IEEE template (IEEE papers are logo-free by convention), but is included for the slides and optional use.
- **Repository:** https://github.com/auuais/FrozenVLM_ClassicCV_Scafold (in the title footnote via `\thanks`).
- Some 2025–2026 arXiv entries use placeholder author fields ("Anonymous"); fill exact author names before submission if this goes beyond the course.
