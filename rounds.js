// The rounds of the colouring game: every visit draws new data from these distributions.
import { rng } from "./engine.js";
const K = 9;
const t3 = r => { let c = 0; for (let k = 0; k < 3; k++) c += r.n() ** 2; return r.n() / Math.sqrt(c / 3) / Math.sqrt(3); };       // variance 1
export const ROUNDS = [
  { id: "shift", m: 50, d: 2, p: r => [r.n(), r.n()], q: r => [r.n() + 1.1, r.n() + .5] },
  { id: "corr", m: 50, d: 2, p: r => [r.n(), r.n()], q: r => { const a = r.n(); return [a, .88 * a + Math.sqrt(1 - .88 ** 2) * r.n()]; } },
  { id: "tails", m: 75, d: 2, p: r => [r.n(), r.n()], q: r => [(r.u() < .5 ? -1 : 1) * (1 + .25 * r.n()) / Math.sqrt(1.0625), (r.u() < .5 ? -1 : 1) * (1 + .25 * r.n()) / Math.sqrt(1.0625)] },
  { id: "three", m: 50, d: 3, p: r => [r.n(), r.n(), r.n()], q: r => { const a = r.n(), b = r.n(); return [a, b, Math.abs(r.n()) * Math.sign(a * b)]; } },
];
export function makeRound(R, seed) {      // Z in random order; labs: K labellings with m ones, one of them the true one
  const r = rng(seed), N = 2 * R.m, rows = []; for (let i = 0; i < N; i++) rows.push([i < R.m ? R.p(r) : R.q(r), i < R.m ? 1 : 0]);
  const mix = a => { for (let i = a.length - 1; i > 0; i--) { const k = r.int(i + 1); [a[i], a[k]] = [a[k], a[i]]; } return a; }; mix(rows);
  const real = Uint8Array.from(rows, v => v[1]), truth = r.int(K), labs = Array.from({ length: K }, (_, k) => k === truth ? real : Uint8Array.from(mix([...real])));
  return { Z: rows.map(v => v[0]), labs, truth, real, m: R.m };
}
