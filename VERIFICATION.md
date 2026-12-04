# Verification

Audit and executed results for this entry, produced in the session
that built it. The kit used throughout is the one named in train.py
(`examples/input`, `examples/reference`, and the checker at
`examples/reference/checker/pack/main.ts`).

## Rules audit (by reading RULES.txt and the example files)

- Input is one JSON object `{"snapshot_date": ..., "games": [...]}`;
  the worked example ex1 has 7 daily counts and no `creator`, the
  practice snapshots have 14 daily counts and all eight fields. The
  program only reads the six fields it needs and uses the actual
  length of `daily_visits`, so both shapes work.
- Eligibility is `visits < 25,000`; the filter is applied before any
  scoring, so an ineligible id can never be emitted. Each game is
  scored once (no duplicate ids possible) and the list is capped
  at 10.
- The answer written is `{"ranked": [...]}` plus a newline, valid
  JSON for zero to ten picks; an empty list is produced whenever the
  drift gate fires.
- Determinism by construction: no randomness, no clock, no network;
  picks are sorted by score with the game id as tie-break, and input
  files are processed in sorted name order.
- Limits: 1 CPU, 2 s per test. Measured below: a single-case run
  takes ~0.15 s including Node startup.

## Training data (train.py)

- 2,325 eligible games across the 12 practice snapshots; the target
  is log1p of (visits after 30 days − visits at the snapshot) from
  the reference `outcomes`.
- Platform drift per practice week: the three no-breakout weeks are
  0.981, 1.045, 1.006; the nine breakout weeks range 1.138–2.091.
  The chosen gate, 1.06, sits in the empty band between them.

## First version, then a revision

First working version: ridge lambda 10, games filtered at cover >= 0.4
and ordered by cover. Leave-one-week-out CV total 5.851 / 12.

- Kit checker (final in-sample model): ex1 1.000, p01 0.170,
  p02 0.173, p03 0.469, p04 0.509, p05 0.299, p06 0.240, p07 0.253,
  p08 0.646, p09 0.143, p10 1.000, p11 1.000, p12 1.000 — 7 of 13 at
  or above their bar.

Revision: train.py was extended into a model-selection search over
the feature set (base 14 vs +2 extra), ridge lambda {3, 10, 30, 100},
cover threshold, drift gate, the ranking key (cover / gain / surplus /
gain per sqrt-need), and a drift-dependent pick cap, all by the same
LOOCV. The winner — lambda 3, order by predicted gain among the
cover-filtered games, no cap, base feature set — scored LOOCV 6.051
against the first version's 5.851, so main.ts was updated to it (new
weights, ordering by predicted gain). The two extra features (single-
day peak, own momentum ratio) did not help and were dropped.

- Kit checker after the revision: ex1 1.000, p01 0.146, p02 0.253,
  p03 0.469, p04 0.509, p05 0.280, p06 0.350, p07 0.309, p08 0.753,
  p09 0.148, p10 1.000, p11 1.000, p12 1.000 — still 7 of 13 at or
  above their bar, with the total up from 6.902 to 7.217 (p08, p06,
  p07, p02 up; p01 and p05 slightly down). Kept, because both the
  cross-validated and the in-sample totals improved and no week
  collapsed.

## Determinism and runtime (executed)

- Two full runs over all 13 public examples produced byte-identical
  output directories (`diff -r` clean).
- One run over all 13 examples took 0.46 s in total; a single-case
  run (p09, 322 games) took 0.149 s wall time including Node
  startup — well inside the 2 s per-test cap.
- train.py reproduces the constants embedded in main.ts: the
  checker's in-sample scores match train.py's printed in-sample
  scores week for week, which confirms the TypeScript and Python
  feature implementations agree.
