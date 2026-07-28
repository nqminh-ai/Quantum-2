# Project Documents

## Theory

- `theory/01_dtqrw_formalism.md` — discrete-time quantum random walk formalism.
- `theory/02_qrw_vs_crw_theory.md` — ballistic vs diffusive variance scaling.
- `theory/03_market_mapping.md` — mapping market signal to coin phase.
- `theory_notes.pdf` — compiled theory document.

Numerical verification of the formalism lives in
`notebooks/01_theory_verification.ipynb`.

## Planning and review

- `../IMPLEMENTATION_PLAN.md` — current workstream and keep/delete manifest.
- `../AUDIT_REPORT.md` — code audit that motivated the refocus.

## History

Two branches were removed from the main line on 2026-07-27 and preserved under
the git tag `legacy-tick-and-vn`:

- **VN market data lane** — reached `decision: NO_GO`
  (`license_and_retention_confirmed` could not be satisfied).
- **Tick-direction prediction lane** — phase 2-6 pipeline, `src/evaluation`,
  `src/reporting`, `src/visualization` and `scripts/audits`. It answered a
  different question than crisis-scenario simulation.

Recover any of it with `git show legacy-tick-and-vn:<path>`. The audit
methodology in `scripts/audits/` from that tag is scheduled for reuse in W6.
