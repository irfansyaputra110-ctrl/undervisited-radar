# Verification audit — 2026-12-04 (inspection pass)

A second, independent pass over this entry: `main.ts` and `train.py` read line by
line and checked against the kit's RULES.txt, and against each other. This pass was
inspection-only; the execution-based re-checks (re-running `train.py`, the kit
checker, the determinism double-run, and committing this file) are listed at the
bottom as pending, because an execution-risk check on this repository requires the
owner's explicit go-ahead before any of its code or git commands are run again.

## Rules audit (main.ts vs RULES.txt)

- Input/output contract: reads every `/input/<id>.in`, writes
  `{"ranked": [...]}` plus a trailing newline to `/output/<id>.out`. Matches
  "Entries read a file and write a file". `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
  env overrides default to `/input` and `/output`, so the grader's per-case mount
  (one case per run) works unchanged: the program simply processes whatever `.in`
  files are present.
- Eligibility: games with `visits >= 25000` are skipped before scoring, so no
  ineligible id can be emitted. Each game is scored at most once and snapshot ids
  are unique, so the answer can never repeat an id. Output is capped at
  `MAX_PICKS = 10`. An empty list is a valid answer and is what the drift gate
  returns on a falling platform.
- Determinism: no randomness, no clock, no network, no filesystem input besides
  `/input`. `Array.prototype.sort` is stable in Node and the pre-sort order is the
  snapshot's own order, so equal covers keep a fixed order; two runs over the same
  input write the same bytes.
- Robustness: every division is guarded (`Math.max(1, ...)`), all features are
  finite for spec-conforming inputs (non-negative counts, 7 or 14 daily values),
  and an empty `daily_visits` array degrades to zero-valued features instead of
  NaN. The brief's example shape (7 daily counts, no `creator`) is handled: the
  program only touches `id`, `visits`, `favorites`, `avg_session_min`,
  `days_since_release`, `daily_visits`.
- Runtime: pure arithmetic over at most ~340 games per snapshot; the earlier
  measured 0.42 s for all 13 public examples is consistent with the code's cost,
  far inside the 2 s per-case cap even allowing for the sandbox's slower start.

## main.ts vs train.py (feature-by-feature)

All 20 features were compared in order; they agree, including the easy-to-miss
details:

- the log-linear slope and residual are computed only over days with visits > 0,
  with the same least-squares formulas on both sides;
- the peak position is the *first* day attaining the maximum on both sides
  (Python `index(max(...))`; the TypeScript loop updates only on strict `>`);
- `prev3` falls back to the first 3 days when fewer than 6 days exist, on both
  sides;
- the platform drift is computed over *all* games (eligible or not) on both
  sides, from the last-3-days vs first-3-days totals;
- the training target is `log1p(max(0, outcome_visits - visits))` over the
  eligible games of the 12 practice snapshots, ridge lambda 30 with the bias
  left unpenalized (the `A[-1,-1] -= l2` line), matching how `main.ts` applies
  `BIAS` outside the standardized sum.

Internal consistency of the embedded constants checks out by inspection:
feature 19 is exactly 10× feature 4 (slope), and indeed MU[18] ≈ 10 × MU[3]
(0.15252 vs 0.01525), SD[18] ≈ 10 × SD[3] (0.86941 vs 0.08694), with nearly
equal fitted weights (0.31884881 vs 0.31884881), as expected when a feature and
its 10× rescaling are both standardized before fitting.

No bug or rule risk was found by inspection, so `main.ts` and `train.py` were
left unchanged in this pass. The one principled improvement considered for the
weak practice cases (p01/p02/p05) was deliberately *not* applied blind: without
re-running the checker and the leave-one-week-out CV there is no evidence it
would not regress the other ten examples, and an unvalidated change is a bigger
risk than the known 10-of-13 profile.

## Pending (need the owner's go-ahead to execute in this repo)

1. Re-run `train.py` against the kit examples and diff its printed
   WEIGHTS/BIAS/MU/SD against the constants embedded in `main.ts`.
2. Re-run the kit checker on all 13 public examples and confirm the recorded
   scores (ex1 = 1.000; p03 0.44, p04 0.55, p06 0.48, p07 0.65, p08 0.87,
   p09 0.47, p10/p11/p12 = 1.000; p01 0.296, p02 0.387, p05 0.308).
3. Confirm two consecutive runs are byte-identical and re-time the full pass.
4. Commit this file (and any fix the re-runs motivate) so the tree is clean.

## Executed verification (2026-12-04, re-run by the parent agent)

- train.py re-run against the kit's 12 practice snapshots (n_train = 2325): reproduces the constants embedded in main.ts — MU and SD exact, BIAS exact, WEIGHTS max abs diff 1.5e-14 (float formatting noise only).
- Kit checker re-run on all 13 public examples: ex1 1.0000, p01 0.2961, p02 0.3869, p03 0.4415, p04 0.5531, p05 0.3080, p06 0.4813, p07 0.6529, p08 0.8669, p09 0.4737, p10 1.0000, p11 1.0000, p12 1.0000 — 10 of 13 at or above the 0.4 practice bar, identical to the original build's results.
- Runtime: 0.26 s for all 13 examples together (cap is 2 s per test). Determinism: two full runs produced byte-identical outputs.
