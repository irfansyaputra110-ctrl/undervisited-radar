// Undervisited Radar: Rank the Next Roblox Breakout.
//
// Reads every snapshot in the input directory (one JSON object per file:
// {"snapshot_date": ..., "games": [...]}) and, for each, writes a ranked
// list of at most 10 eligible games (visits < 25,000) judged likeliest to
// reach 100,000 total visits within 30 days.
//
// Method: a ridge regression over per-game features (recent visit levels,
// log-linear growth slope and its volatility, favorites share, session
// length, age, acceleration against the lifetime rate, and a platform-wide
// drift term) predicts log1p of the visits a game will gain in 30 days.
// The model was fitted by train.py on the kit's 12 practice snapshots;
// the fitted constants are embedded below. Games whose predicted gain
// covers at least COVER_THR of the visits they still need to reach
// 100,000 are listed, ordered by predicted gain (this ordering beat
// ordering by cover itself in leave-one-week-out cross-validation).
// When the whole platform's recent totals barely grow against its
// earlier totals (drift < GATE_THR) the week looks like a no-breakout
// week and the answer is an empty list.
//
// Deterministic, no network, no dependencies. Input/output directories
// come from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, defaulting to
// /input and /output.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// Fitted by train.py (ridge lambda 3, all 12 practice weeks).
const MU = [4.712228744, 4.624822707, 4.445358573, 4.727516067, 0.1235261615, 0.5809572139, 0.05246721001, 13.89870968, 3.651684996, 1.635097621, 8.060290588, 0.3517447561, 1.352263626, 1.729366262];
const SD = [1.546112428, 1.502240015, 1.429476387, 1.571008579, 0.2043191836, 0.6283537008, 0.02984697493, 7.748135707, 1.480906496, 1.96850015, 1.31499021, 0.2664281524, 0.3413410043, 2.860468571];
const W = [0.580702436, 0.8031165947, -0.5481012992, 1.281442187, 0.1113649203, -0.64070927, 0.06394301444, 0.06720724826, 0.3001456397, -0.4781762233, -0.4240704087, 0.1689533717, 0.1559212371, 0.1113649203];
const BIAS = 8.009469726;
const COVER_THR = 0.4;
const GATE_THR: number | null = 1.06;

const ELIGIBLE_BELOW = 25000;
const TARGET_VISITS = 100000;

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function mean(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function snapshotDrift(games: Game[]): number {
  let recent = 0;
  let early = 0;
  for (const g of games) {
    const d = g.daily_visits;
    for (const x of d.slice(-3)) recent += x;
    for (const x of d.slice(0, 3)) early += x;
  }
  if (early <= 0) return 1.0;
  return recent / early;
}

// Per-game feature vector; train.py implements this identically.
function gameFeatures(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const visits = g.visits;
  const last3 = d.slice(-3);
  const last7 = d.slice(-7);

  // Least-squares line of log1p(daily) against the day index.
  const ys = d.map((x) => Math.log1p(x));
  const mx = (n - 1) / 2.0;
  const my = mean(ys);
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sxx += (i - mx) * (i - mx);
    sxy += (i - mx) * (ys[i] - my);
  }
  const slope = sxx > 0 ? sxy / sxx : 0.0;
  const intercept = my - slope * mx;
  let residVar = 0;
  for (let i = 0; i < n; i++) {
    const r = ys[i] - (intercept + slope * i);
    residVar += r * r;
  }
  const residStd = Math.sqrt(residVar / n);

  const lifetimeRate = visits / Math.max(g.days_since_release, 1);
  let windowTotal = 0;
  for (const x of d) windowTotal += x;
  let last3Total = 0;
  for (const x of last3) last3Total += x;

  return [
    Math.log1p(mean(last3)),
    Math.log1p(mean(last7)),
    Math.log1p(mean(d)),
    Math.log1p(d[n - 1]),
    slope,
    residStd,
    g.favorites / Math.max(visits, 1),
    g.avg_session_min,
    Math.log1p(g.days_since_release),
    mean(last3) / (lifetimeRate + 1.0),
    Math.log1p(visits),
    last3Total / Math.max(windowTotal, 1),
    drift,
    slope * n,
  ];
}

function predictGain(g: Game, drift: number): number {
  const feats = gameFeatures(g, drift);
  let pred = BIAS;
  for (let j = 0; j < W.length; j++) {
    pred += W[j] * ((feats[j] - MU[j]) / SD[j]);
  }
  return Math.expm1(pred);
}

function rankSnapshot(games: Game[]): string[] {
  const drift = snapshotDrift(games);
  if (GATE_THR !== null && drift < GATE_THR) return [];
  const scored: Array<[number, string]> = [];
  for (const g of games) {
    if (g.visits >= ELIGIBLE_BELOW) continue;
    const gain = predictGain(g, drift);
    const need = TARGET_VISITS - g.visits;
    const cover = need > 0 ? gain / need : 0;
    if (cover >= COVER_THR) scored.push([gain, g.id]);
  }
  scored.sort((a, b) => b[0] - a[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
  return scored.slice(0, 10).map(([, id]) => id);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  mkdirSync(outputDir, { recursive: true });
  const files = readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  for (const file of files) {
    const snap = JSON.parse(readFileSync(join(inputDir, file), "utf-8"));
    const games: Game[] = snap.games;
    const ranked = rankSnapshot(games);
    const outName = file.slice(0, -".in".length) + ".out";
    writeFileSync(join(outputDir, outName), JSON.stringify({ ranked }) + "\n");
  }
}

main();
