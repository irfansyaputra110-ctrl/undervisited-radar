# Undervisited Radar — rank the next Roblox breakout

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty ($500 in USDC).

`main.ts` (Node 22, no dependencies) reads each snapshot at `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`: up to 10 games with fewer than 25,000 visits,
ranked by how likely they are to reach 100,000 visits within 30 days.

How it works:

- A ridge regression over 20 per-game features (recent visit levels, log-linear growth
  slope and its residual volatility, favorites share, session length, age, acceleration
  versus the game's lifetime rate, platform drift, …), fitted on the kit's 12 practice
  snapshots — see `train.py`. The model predicts the visits a game gains over the next
  30 days; a game's score is that prediction divided by the visits it still needs.
- Games scoring at least 0.5 are listed, strongest first, at most 10.
- If the whole platform is drifting down (last-3-days vs first-3-days total visits
  below 1.07), the week looks like one where nothing breaks out and the answer is empty.

Deterministic, offline, runs in well under the 2-second per-test cap.
