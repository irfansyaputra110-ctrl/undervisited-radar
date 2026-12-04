# Undervisited Radar

Ranks the next Roblox breakout: given one snapshot of game records,
it names up to 10 games that are still under 25,000 total visits and
are judged likeliest to pass 100,000 total visits within the 30 days
after the snapshot, likeliest first. Some weeks nothing breaks out;
for those the correct answer, and this program's answer, is an empty
list.

## Running it

```
node main.ts
```

Reads every `*.in` file in the input directory and writes the matching
`*.out` file (`{"ranked": [...]}`) in the output directory. The
directories come from `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` and
default to `/input` and `/output`. Node.js 22+, no dependencies, no
network, deterministic.

## How it works

1. **Platform drift.** The snapshot's drift is the platform-wide total
   of the last 3 days of the window divided by the total of the first
   3 days. In the practice data the no-breakout weeks all sit at
   drift <= 1.045 and every breakout week at >= 1.138, so below a gate
   of 1.06 the program answers an empty list.
2. **Gain model.** A ridge regression over 14 per-game features —
   recent visit levels (last 3 days, last 7 days, whole window, last
   day), the log-linear growth slope over the window and the residual
   volatility around it, favorites share, average session length, age,
   recent acceleration against the game's lifetime daily rate, current
   scale, the share of the window's visits in its last 3 days, the
   platform drift, and the slope over the whole window — predicts
   log1p of the visits the game will gain in the next 30 days.
3. **Selection.** A game is listed when its predicted gain covers at
   least 0.4 of the visits it still needs to reach 100,000; the listed
   games are ordered by predicted gain, at most 10.

## Training

`train.py` (Python 3, standard library only) fits the model on the
kit's 12 practice snapshots, whose reference files give every game's
visit total 30 days later. Model selection — ridge lambda, the cover
threshold, the drift gate, the ranking key, a pick cap, and an extended
feature set — is done by leave-one-week-out cross-validation scored
with the competition's own DCG-like formula. It prints the fitted
constants that are embedded in `main.ts`; re-running it reproduces
them. See VERIFICATION.md for the audit and the measured results.
