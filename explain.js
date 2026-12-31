// The explanation after a rejection: the inputs of the explanation network and of the index head (Python: explain.features), and their calibrated outputs.
import { avgRanks, ndtri, median, tOfTriangles, logsfAD, logsfChi, rng, lse } from "./engine.js";

// change of T when one column is left out of every distance, columns a to b - 1; the views' bandwidths are recomputed
export function dropColumns({ X, Dm, c, same, N, d, m, l }, a, b) {
  const V = Dm.length, np = Dm[0].length, w = Dm.map(() => new Float64Array(np)), out = new Float64Array(b - a);
  for (let j = a; j < b; j++) { try { for (let v = 0; v < V; v++) { const D = Dm[v], x = X[v], o = w[v]; for (let i = 0, q = 0; i < N; i++) { const xi = x[i * d + j]; for (let k = i + 1; k < N; k++, q++) { const t = D[q] - Math.abs(xi - x[k * d + j]); o[q] = t > 0 ? t : 0; } } const s = -1 / (c[v] * median(o, same)); for (let q = 0; q < np; q++) o[q] = Math.exp(o[q] * s); } out[j - a] = tOfTriangles(w, N, m, l); } catch { out[j - a] = NaN; } }
  return out;
}

// classical contrasts of one labelling: 9 per column from the margins, 4 from the correlations of the normal scores
export function contrastPrep(Z, kept) { const N = Z.length; return kept.map(c => { const z = Float64Array.from(Z, r => r[c]), o = Int32Array.from({ length: N }, (_, i) => i).sort((a, b) => z[a] - z[b]), r = avgRanks(z), s = Float64Array.from(r, v => ndtri((v - .5) / N)); return { z, o, s }; }); }
export function contrastOne(C, l) {
  const d = C.length, N = l.length, n = [0, 0]; for (const v of l) n[v]++; const M = new Float64Array(d * 9), K = new Float64Array(d * 4), P = [0, 1].map(g => new Float64Array(d * n[g])), Q = [0, 1].map(g => new Float64Array(d * n[g])), q = [0, 1].map(g => ndTable(n[g]));
  for (let j = 0; j < d; j++) { const { z, o, s } = C[j], L = [], pm = [0, 0, 0, 0];
    for (let g = 0; g < 2; g++) { const ng = n[g], b = new Float64Array(6), x = new Float64Array(ng), id = new Int32Array(ng); let k = 0; for (let i = 0; i < N; i++) if (l[o[i]] === g) { x[k] = z[o[i]]; id[k++] = o[i]; }
      for (let i = 0; i < ng; i++) { let w = 1; b[0] += x[i]; for (let r = 1; r < 6; r++) { w *= (i - r + 1) / (ng - r); b[r] += w * x[i]; } } for (let r = 0; r < 6; r++) b[r] /= ng;
      const l2 = 2 * b[1] - b[0], e = Math.max(l2, 1e-12); L[g] = [b[0], l2, (6 * b[2] - 6 * b[1] + b[0]) / e, (20 * b[3] - 30 * b[2] + 12 * b[1] - b[0]) / e, (70 * b[4] - 140 * b[3] + 90 * b[2] - 20 * b[1] + b[0]) / e];
      const u = P[g].subarray(j * ng, (j + 1) * ng), pos = new Float64Array(ng); for (let i = 0; i < ng;) { let h = i; while (h + 1 < ng && x[h + 1] === x[i]) h++; const v = i === h ? q[g][i] : ndtri(((i + h) / 2 + .5) / ng); for (let t = i; t <= h; t++) pos[t] = v; i = h + 1; }
      where[g](l, id, pos, u); std(u); const w = Q[g].subarray(j * ng, (j + 1) * ng); for (let i = 0; i < ng; i++) w[i] = u[i] * u[i]; std(w); }
    for (let i = 0; i < N; i++) { let v = 1; const f = l[i] ? -1 / n[1] : 1 / n[0]; for (let r = 0; r < 4; r++) { v *= s[i]; pm[r] += f * v; } }
    const [y, x] = L, e = Math.max(.5 * (x[1] + y[1]), 1e-12); M.set([(y[0] - x[0]) / e, Math.log(Math.max(y[1], 1e-12) / Math.max(x[1], 1e-12)), y[2] - x[2], y[3] - x[3], y[4] - x[4], ...pm], j * 9); }
  const dot = (A, n, a, b) => { let s = 0; const p = a * n, q = b * n; for (let i = 0; i < n; i++) s += A[p + i] * A[q + i]; return s / n; };
  for (let a = 0; a < d; a++) for (let b = a + 1; b < d; b++) { const r0 = dot(P[0], n[0], a, b), r1 = dot(P[1], n[1], a, b), dr = Math.abs(r0 - r1), dq = Math.abs(dot(Q[0], n[0], a, b) - r0 * r0 - dot(Q[1], n[1], a, b) + r1 * r1); for (const j of [a, b]) { const t = j * 4; if (dr > K[t]) K[t] = dr; K[t + 1] += dr / d; if (dq > K[t + 2]) K[t + 2] = dq; K[t + 3] += dq / d; } }
  return { M, K };
}
const cache = new Map(), ndTable = n => { if (!cache.has(n)) cache.set(n, Float64Array.from({ length: n }, (_, i) => ndtri((i + .5) / n))); return cache.get(n); };
const std = u => { let m = 0, s = 0; for (const v of u) m += v; m /= u.length; for (const v of u) s += (v - m) ** 2; s = Math.sqrt(s / u.length) + 1e-12; for (let i = 0; i < u.length; i++) u[i] = (u[i] - m) / s; };
const place = g => (l, id, val, u) => { let r = where.rank; if (!r || r.l !== l) { r = { l, at: new Int32Array(l.length) }; const c = [0, 0]; for (let i = 0; i < l.length; i++) r.at[i] = c[l[i]]++; where.rank = r; } for (let i = 0; i < id.length; i++) u[r.at[id[i]]] = val[i]; }, where = { 0: place(0), 1: place(1), rank: null };
export function combine(R) {              // R[0] the true labelling, the others random -> centred and scaled (d, 13)
  const d = R[0].M.length / 9, out = new Float64Array(d * 13); for (const [k, w, o] of [["M", 9, 0], ["K", 4, 9]]) for (let j = 0; j < d; j++) for (let c = 0; c < w; c++) { let m = 0, s = 0; const n = R.length - 1, i = j * w + c; for (let r = 1; r <= n; r++) m += R[r][k][i] / n; for (let r = 1; r <= n; r++) s += (R[r][k][i] - m) ** 2 / n; out[j * 13 + o + c] = (R[0][k][i] - m) / (Math.sqrt(s) + 1e-9); } return out;
}

// eight nearest-neighbour estimates of the index
export function neighbours(Z, kept, st, l) {
  const { vw, p, m } = st, N = p.N, r0 = (m * (m - 1) + (N - m) * (N - m - 1)) / (N * (N - 1)), S = kept.map(c => { let a = 0, s = 0; for (const r of Z) a += r[c] / N; for (const r of Z) s += (r[c] - a) ** 2; s = Math.max(Math.sqrt(s / (N - 1)), 1e-12); return Float64Array.from(Z, r => (r[c] - a) / s); }), est = [], at = (i, k) => i < k ? i * (2 * N - i - 1) / 2 + k - i - 1 : k * (2 * N - k - 1) / 2 + i - k - 1;
  const De = new Float64Array(N * (N - 1) / 2); for (const x of S) for (let i = 0, q = 0; i < N; i++) for (let k = i + 1; k < N; k++) De[q++] += (x[i] - x[k]) ** 2; const Dl = new Float64Array(De.length); vw.Dm.forEach((D, v) => { const f = 1 / Math.max(vw.med[v], 1e-8); for (let q = 0; q < Dl.length; q++) Dl[q] += D[q] * f; });
  const kth = Math.min(10, N - 1), ew = Float64Array.from({ length: N }, (_, r) => Math.exp(-r / 10)); for (const D of [De, Dl]) { let a = 0, b = 0, c = 0; for (let i = 0; i < N; i++) { const o = []; for (let k = 0; k < N; k++) if (k !== i) o.push(k); const v = new Float64Array(N); for (const k of o) v[k] = D[at(i, k)]; o.sort((x, y) => v[x] - v[y]); a += l[o[0]] === l[i]; let s = 0, t = 0, u = 0; for (let r = 0; r < N - 1; r++) { const h = l[o[r]] === l[i]; if (r < kth) s += h; t += ew[r]; if (h) u += ew[r]; } b += s / kth; c += u / t; } est.push(...[a, b, c].map(v => (v / N - r0) / (1 - r0))); }
  const pv = vw.W.map(w => { let r = 0; for (let i = 0; i < N; i++) { let s = 0, t = 0; for (let k = 0; k < N; k++) { const x = w[i * N + k]; t += x; if (l[k] === l[i]) s += x; } r += s / Math.max(t, 1e-30); } return (r / N - r0) / (1 - r0); }); return [...est, pv.reduce((a, b) => a + b, 0) / pv.length, Math.max(...pv)];
}

export async function explain(net, Z, lab, st, one, { seed = 1, perms = null, pool = null, onProgress } = {}) {
  const l = Uint8Array.from(lab), { p, enc, vw, Q, m } = st, { N, d, kept } = p, V = net.V, D = net.D, E = net.ex, F = D + 13 + V + 4, tok = new Float32Array(d * F), r = rng(seed), steps = E.K + 1 + d; let done = 0; const tick = k => { done += k; onProgress?.("explain", done / steps); };
  const prep = { X: vw.X, Dm: vw.Dm, c: vw.c, same: vw.same, N, d, m, l }, C = contrastPrep(Z, kept), L = [l]; for (let k = 0; k < E.K; k++) { if (perms) L.push(Uint8Array.from(perms[k])); else { const s = l.slice(); for (let i = N - 1; i > 0; i--) { const q = r.int(i + 1), t = s[i]; s[i] = s[q]; s[q] = t; } L.push(s); } }
  let R, drop; if (pool && N * N * d > 2e6) { const h = pool.share({ prep, C }), cs = Math.max(1, Math.ceil(d / (4 * pool.n))), jobs = []; for (let a = 0; a < d; a += cs) jobs.push(h("drop", { a, b: Math.min(d, a + cs) }).then(v => (tick(v.length), v))); const c = L.map(q => h("contrast", { l: q }).then(v => (tick(1), v))); R = await Promise.all(c); drop = Float64Array.from((await Promise.all(jobs)).flatMap(v => Array.from(v))); h.end(); }
  else { R = L.map(q => { const v = contrastOne(C, q); tick(1); return v; }); drop = dropColumns(prep, 0, d); tick(d); }
  const cl = combine(R), Tref = one.T, lp0 = logsfChi(one.T, V), z = Q.z(l), fix = v => Number.isFinite(v) ? v : 0;
  for (let j = 0; j < d; j++) { const t = tok.subarray(j * F, (j + 1) * F); for (let k = 0; k < D; k++) { const i = j * D + k, mx = enc.m1[i], my = (N * enc.ebar[i] - m * mx) / (N - m); t[k] = fix((mx - my) / Math.max(1e-6, Math.sqrt(enc.var[i] * (1 / m + 1 / (N - m))))); } for (let k = 0; k < 13; k++) t[D + k] = fix(cl[j * 13 + k]); for (let v = 0; v < V; v++) t[D + 13 + v] = vw.om[j][v]; const lp = logsfAD(one.A[j]); t.set([fix((Tref - drop[j]) / Math.max(Tref, 1e-6)), vw.lwc[j], lp, Math.exp(vw.lwc[j] - lp - one.sel)], D + 13 + V); }
  const glob = Float32Array.from([...z, ...vw.c.map(Math.log), Math.log1p(Math.max(one.T, 0)), m / N, vw.lw0, -lp0, one.sel, Math.exp(vw.lw0 - lp0 - one.sel), Math.log(N), Math.log(d)], fix), kmd = neighbours(Z, kept, st, l), T = (a, s) => new net.ort.Tensor("float32", a, s);
  const q = await net.types.run({ tok: T(tok, [d, F]), glob: T(glob, [glob.length]) }), ty = await q.type.getData(), co = await q.col.getData(), g2 = Float32Array.from([...glob, ...kmd, m / N], fix), ix = await (await net.index.run({ tok: T(tok, [d, F]), glob: T(g2, [g2.length]) })).index.getData(), sg = x => 1 / (1 + Math.exp(-x)), a = sg(ix[1]), b = sg(ix[2]);
  const types = E.classes.map((c, k) => { const rho = Array.from({ length: d }, (_, j) => sg(co[j * 7 + k] / E.Tc)), pr = sg(ty[k] / E.Tm); return { id: c, p: pr, in: pr >= E.s, rho, set: rho.map((v, j) => v >= E.thr[k] ? j : -1).filter(j => j >= 0) }; });
  return { types, index: sg(ix[0]), lo: Math.max(0, Math.min(a, b) - E.c), hi: Math.min(1, Math.max(a, b) + E.c), tok, glob, kmd };
}
