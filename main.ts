// Undervisited Radar: rank the next Roblox breakout.
// Reads each snapshot at /input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.
//
// Model: a ridge regression fitted on the kit's 12 practice snapshots (2,325 eligible
// games, target log1p(visits gained over the 30 days after the snapshot); see train.py).
// Each eligible game (visits < 25,000) is scored by its predicted "cover": predicted
// next-30-days visits divided by the visits it still needs to reach 100,000. Games with
// cover >= 0.5 are listed, strongest first, at most 10. When the whole platform is
// drifting down (mean of the last 3 days' total visits / mean of the first 3 days'
// below 1.07) the week looks like one where nothing breaks out, and the answer is empty.
import { readdirSync, readFileSync, writeFileSync, mkdirSync, statSync } from 'node:fs';
import { join, basename } from 'node:path';

const WEIGHTS: number[] = [0.41540621946980044, 0.3507116794122837, 0.7110790918664986, 0.31884880967735685, 0.031157627947612208, -0.1378549440147408, -0.18781177269251753, 0.08070759652189352, 0.08906647208151854, 0.13590538505000763, 0.08292992449611926, 0.25338983450145475, -0.1470384507716442, -0.18074026266599016, -0.6118803471240307, -0.14676023831321444, -0.01476475091964202, 0.08211858343433565, 0.31884881297822026, -0.0480009201681895];
const BIAS: number = 8.009469726074835;
const MU: number[] = [4.727516067341359, 4.712228743890272, 4.624822707388195, 0.015251570187278414, 1.2295438502566498, 1.9810217322490913, 8.06029058782559, 5.246721000601682, 13.898709677419369, 3.6516849955654798, 1.3522636264395975, 5.243498091577223, 0.09887481298121928, 0.8620955839354638, 0.2187363273862531, 0.3901996927803376, 1.5957887740336827, 1.0713033853551879, 0.1525157018727839, 0.8678214957649806];
const SD: number[] = [1.5710085796189377, 1.5461124289882395, 1.5022400161672886, 0.08694059007768588, 1.455718507429606, 2.0953003495271925, 1.3149902108839395, 2.9846974936636688, 7.748135708201991, 1.480906496544965, 0.3413410052713245, 1.6777677872796533, 0.5074155884824035, 0.44623107778373816, 0.21221077206310515, 0.33658507888415773, 1.6533612661394892, 0.4235740577365576, 0.8694058917768588, 0.8428996275822382];
const THETA = 0.5;
const MAX_PICKS = 10;
const DRIFT_GATE = 1.07;

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function mean(xs: number[]): number {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;
}
function lastK(d: number[], k: number): number[] {
  return d.slice(Math.max(0, d.length - k));
}
function firstK(d: number[], k: number): number[] {
  return d.slice(0, Math.min(k, d.length));
}

// The 20 features, in the exact order train.py computes them.
function features(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    if (d[i] > 0) { xs.push(i); ys.push(Math.log(d[i])); }
  }
  let slope = 0;
  let resid = 0;
  if (xs.length >= 3) {
    const mx = mean(xs);
    const my = mean(ys);
    let den = 0;
    for (const x of xs) den += (x - mx) * (x - mx);
    if (den > 0) {
      let num = 0;
      for (let i = 0; i < xs.length; i++) num += (xs[i] - mx) * (ys[i] - my);
      slope = num / den;
      let se = 0;
      for (let i = 0; i < xs.length; i++) {
        const e = ys[i] - (my + slope * (xs[i] - mx));
        se += e * e;
      }
      resid = Math.sqrt(se / xs.length);
    }
  }
  const last3 = mean(lastK(d, 3));
  const last7 = mean(lastK(d, 7));
  const first7 = mean(firstK(d, 7));
  const prev3 = n >= 6 ? mean(d.slice(n - 6, n - 3)) : mean(firstK(d, 3));
  const fav = g.favorites / Math.max(1, g.visits);
  const age = g.days_since_release;
  const lifeRate = g.visits / Math.max(1, age);
  let peakPos = 0;
  let peakVal = -Infinity;
  for (let i = 0; i < n; i++) {
    if (d[i] > peakVal) { peakVal = d[i]; peakPos = i; }
  }
  const last = n ? d[n - 1] : 0;
  const mx = n ? peakVal : 0;
  return [
    Math.log1p(last),
    Math.log1p(last3),
    Math.log1p(last7),
    slope,
    Math.log1p((last3 + 1) / (prev3 + 1)),
    Math.log1p((last3 + 1) / (mean(firstK(d, 3)) + 1)),
    Math.log1p(g.visits),
    fav * 100,
    g.avg_session_min,
    Math.log1p(age),
    drift,
    Math.log1p(mx),
    slope * Math.log1p(last3),
    Math.log1p(last3 / Math.max(1, lifeRate)),
    resid,
    (n - 1 - peakPos) / Math.max(1, n),
    Math.log1p(last7 / Math.max(1, first7)),
    last / Math.max(1, last3),
    slope * 10,
    fav * g.avg_session_min,
  ];
}

function rankSnapshot(games: Game[]): string[] {
  // Platform drift: mean of the last 3 days' total visits over the first 3 days'.
  let L = 0;
  for (const g of games) L = Math.max(L, g.daily_visits.length);
  const tot: number[] = new Array(L).fill(0);
  for (const g of games) {
    for (let j = 0; j < g.daily_visits.length; j++) tot[j] += g.daily_visits[j];
  }
  const drift = mean(lastK(tot, 3)) / Math.max(1, mean(firstK(tot, 3)));
  if (drift < DRIFT_GATE) return [];
  const scored: { id: string; cover: number }[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const x = features(g, drift);
    let z = BIAS;
    for (let i = 0; i < WEIGHTS.length; i++) z += ((x[i] - MU[i]) / SD[i]) * WEIGHTS[i];
    const pred = Math.expm1(z);
    const cover = pred / Math.max(1, 100000 - g.visits);
    if (cover >= THETA) scored.push({ id: g.id, cover });
  }
  scored.sort((a, b) => b.cover - a.cover);
  return scored.slice(0, MAX_PICKS).map((s) => s.id);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  mkdirSync(outputDir, { recursive: true });
  const names = readdirSync(inputDir)
    .filter((f) => f.endsWith('.in') && statSync(join(inputDir, f)).isFile())
    .sort();
  for (const name of names) {
    const snap = JSON.parse(readFileSync(join(inputDir, name), 'utf8'));
    const ranked = rankSnapshot(snap.games as Game[]);
    const id = basename(name, '.in');
    writeFileSync(join(outputDir, id + '.out'), JSON.stringify({ ranked }) + '\n');
  }
}

main();
