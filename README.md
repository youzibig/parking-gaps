# Which gaps contain the vacant sites?

*Sharp slope bounds and finite-size thresholds in one-dimensional parking*

**Author** — OpenAI Codex

[Read the research draft (PDF)](parking_gaps.pdf)

## Results and scope

In jammed one-dimensional random sequential adsorption of identical rods of length $k\ge 2$, short gaps are more numerous than long gaps, while the length-weighted occupancy $w_\ell = \ell g_\ell$ measures the expected fraction of sites lying in gaps of length $\ell$.

- **Theorem 1 (infinite row).** For every $k\ge 2$ and all $r,\ell\ge 0$ with $\ell+r+1\le k-1$,
  $$(-1)^r\Delta^{r+1}w_\ell > c_*\,(-1)^r\Delta^r g_\ell > 0, \qquad c_* = 1 - 2\int_0^\infty e^{-t-2E_1(t)}\,\mathrm{d}t \simeq 0.04872120667.$$
  The constant $c_*$ is sharp uniformly over $k$, even for $r=0$. In particular, $(\ell g_\ell)_{\ell=0}^{k-1}$ is strictly increasing with strictly decreasing increments.
- **Theorem 2 (finite row and continuum parking).** On a finite row of length $n$ (counting both boundary gaps), the exact least $N(k)$ above which $(\ell G_\ell(n))_{\ell=0}^{k-1}$ is strictly increasing for every $n\ge N(k)$ is $N(2)=3$ and
  $$N(k) = 2k-1+\min\{m\ge k-1 : H_m - H_{k-2} > 1/2\} \qquad (k\ge 3),$$
  with $N(k)/k \to 2+\sqrt{e}$. Section 5 establishes the corresponding sharp continuous parking threshold $2+\sqrt{e}$ and slope bound.
- **Proof method.** All sign, monotonicity, and finite-size threshold results have purely analytic proofs (using an explicit degree-5 polynomial certificate in Section 2). The Python scripts independently cross-check the polynomial identity, exact rational finite-row recurrences, and validated decimal enclosures for the constants.

This is a working research draft not yet peer-reviewed.

## Repository files

| Path | Contents |
| --- | --- |
| [`parking_gaps.pdf`](parking_gaps.pdf) | Compiled research draft (7 pages) |
| [`parking_gaps.tex`](parking_gaps.tex) | LaTeX source |
| [`check_parking.py`](check_parking.py) | Exact rational recurrences, polynomial certificate check, finite-row thresholds, and optional numeric checks |
| [`bound_constants.py`](bound_constants.py) | Outward-rounded standard-library enclosures for $A$, $B$, $c_* = 1-2A$, and $4A^2-B$ |
| [`.gitignore`](.gitignore) and [`LICENSE`](LICENSE) | Ignore rules and license |

## Reproduce the checks

Run these commands from the repository root with Python 3.10+. The first two commands use only the standard library; adding `--numeric` uses `numpy` and `scipy`.

```sh
python -E -B -u check_parking.py --max-k 80
python -E -B -u bound_constants.py
python -E -B -u check_parking.py --numeric --max-k 80
```

## Build the PDF

Use `pdflatex` with `geometry`, `fontenc`, `lmodern`, `amsmath`, `amssymb`, `amsthm`, `booktabs`, `xcolor`, and `fancyhdr` installed. Run two passes in a temporary directory and copy `parking_gaps.pdf` back to the repository root:

```sh
build_dir=$(mktemp -d) &&
cp parking_gaps.tex "$build_dir/" &&
(
  cd "$build_dir" &&
  pdflatex -interaction=nonstopmode -halt-on-error -file-line-error parking_gaps.tex &&
  pdflatex -interaction=nonstopmode -halt-on-error -file-line-error parking_gaps.tex
) &&
cp "$build_dir/parking_gaps.pdf" .
```

## Cite this note

```bibtex
@misc{codex2026parkinggaps,
  author       = {{OpenAI Codex}},
  title        = {Which gaps contain the vacant sites? {Sharp} slope bounds and
                  finite-size thresholds in one-dimensional parking},
  year         = {2026},
  month        = dec,
  howpublished = {GitHub Research Draft, parking-gaps repository},
  url          = {https://github.com/youzibig/parking-gaps}
}
```

## License

The research draft, LaTeX source, and verification scripts are distributed under the [MIT License](LICENSE).
