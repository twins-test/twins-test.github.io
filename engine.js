// The TWINS test in the browser: the same computation as the Python code, checked against it in test/.
// Z: array of rows (numbers); lab: 1 = first sample, 0 = second sample.
const TINY = 1e-12, CLIP = 1e15;

export function rng(seed) {               // xoshiro128**, seeded by splitmix32
  let s = [0, 0, 0, 0].map(() => { seed = (seed + 0x9e3779b9) | 0; let t = seed ^ (seed >>> 16); t = Math.imul(t, 0x21f0aaad); t ^= t >>> 15; t = Math.imul(t, 0x735a2d97); return (t ^ (t >>> 15)) >>> 0; });
  const rot = (x, k) => (x << k) | (x >>> (32 - k));
  const next = () => { const r = Math.imul(rot(Math.imul(s[1], 5), 7), 9) >>> 0, t = s[1] << 9; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rot(s[3], 11); return r; };
  const f = () => (next() >>> 5) * 67108864 / 9007199254740992 + (next() >>> 6) / 9007199254740992;
  let spare = null;
  return { u: f, int: n => Math.floor(f() * n), n: () => { if (spare !== null) { const z = spare; spare = null; return z; } let a, b, r; do { a = 2 * f() - 1; b = 2 * f() - 1; r = a * a + b * b; } while (r >= 1 || r === 0); const c = Math.sqrt(-2 * Math.log(r) / r); spare = b * c; return a * c; } };
}

export function ndtri(p) {                // Wichura (1988), AS 241, PPND16
  const q = p - 0.5; let r;
  if (Math.abs(q) <= 0.425) { r = 0.180625 - q * q;
    return q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r + 45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r + 133.14166789178437745) * r + 3.387132872796366608) /
      (((((((5226.495278852854561 * r + 28729.085735721942674) * r + 39307.89580009271061) * r + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r + 42.313330701600911252) * r + 1); }
  r = Math.sqrt(-Math.log(q < 0 ? p : 1 - p)); let v;
  if (r <= 5) { r -= 1.6;
    v = (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r + 1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r + 4.6303378461565452959) * r + 1.42343711074968357734) /
      (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r + 0.14810397642748007459) * r + 0.68976733498510000455) * r + 1.6763848301838038494) * r + 2.05319162663775882187) * r + 1);
  } else { r -= 5;
    v = (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r + 0.026532189526576123093) * r + 0.29656057182850489123) * r + 1.7848265399172913358) * r + 5.4637849111641143699) * r + 6.6579046435011037772) /
      (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r + 0.0148753612908506148525) * r + 0.13692988092273580531) * r + 0.59983220655588793769) * r + 1); }
  return q < 0 ? -v : v;
}
export function avgRanks(col) {
  const N = col.length, o = Array.from({ length: N }, (_, i) => i).sort((a, b) => col[a] - col[b]), r = new Float64Array(N);
  for (let i = 0; i < N;) { let j = i; while (j + 1 < N && col[o[j + 1]] === col[o[i]]) j++; for (let k = i; k <= j; k++) r[o[k]] = (i + j) / 2 + 1; i = j + 1; }
  return r;
}
const quant = (s, p) => { const h = (s.length - 1) * p, l = Math.floor(h), hi = Math.min(l + 1, s.length - 1); return s[l] + (h - l) * (s[hi] - s[l]); };

export function preprocess(Z) {           // -> x (N, d', 2) as two column-major arrays, kept column indices
  const N = Z.length, D = Z[0].length, kept = [], A = [], B = [];
  for (let j = 0; j < D; j++) {
    const c = Float64Array.from(Z, r => r[j]);
    if (!c.every(Number.isFinite)) throw new Error("nonfinite");
    if (c.every(v => v === c[0])) continue;
    const s = c.slice().sort(), med = s[(N - 1) >> 1]; let sc = quant(s, .75) - quant(s, .25);
    if (sc < TINY) { let m = 0; for (const v of c) m += v; m /= N; let q = 0; for (const v of c) q += (v - m) ** 2; sc = Math.sqrt(q / (N - 1)); }
    if (sc < TINY) continue;
    const r = avgRanks(c);
    kept.push(j); A.push(Float32Array.from(c, v => Math.asinh(Math.max(-CLIP, Math.min(CLIP, (v - med) / sc))))); B.push(Float32Array.from(r, v => ndtri((v - .5) / N)));
  }
  if (!kept.length) throw new Error("constant");
  return { N, d: kept.length, kept, A, B };
}

// ---------------------------------------------------------------- the network, layer by layer in chunks of sequences
export class Net {
  constructor(ort, get, opts, pool = null) { this.ort = ort; this.get = get; this.opts = opts; this.s = {}; this.pool = pool; }
  async load(onProgress) {                // get(name) -> ArrayBuffer
    this.small = JSON.parse(new TextDecoder().decode(await this.get("small.json"))); this.D = this.small.cfg.D; this.V = this.small.cfg.V; this.H = this.small.cfg.heads;
    const names = ["cell", "head"]; for (let k = 0; k < this.small.blocks; k++) names.push("row_" + k, "col_" + k);
    let done = 0; this.bufs = {}; await Promise.all(names.map(async n => { this.bufs[n] = await this.get(n + ".onnx"); onProgress?.(++done / names.length); }));
    for (const n of names) this.s[n] = await this.ort.InferenceSession.create(new Uint8Array(this.bufs[n]), this.opts);
  }
  async part(name, E, dims, out, y) {     // one chunk on this thread
    const t = new this.ort.Tensor("float32", E, dims), f = { E: t }; if (y) f.y = new this.ort.Tensor("float32", y, [y.length]); const r = await this.s[name].run(f), o = {}; for (const k of out) { o[k] = await r[k].getData(); r[k].dispose?.(); } t.dispose?.(); return o;
  }
  async run(name, E, S, L, W, out, y) {   // E (S, L, W) -> all outputs, chunked over the S sequences
    const att = name !== "cell" && name !== "head", big = this.pool && S * L > 3000, res = {}; let cs = Math.max(1, Math.min(S, Math.floor(3.2e4 / L), att ? Math.floor(3e7 / (this.H * L * L)) : S)); if (big) cs = Math.max(1, Math.min(cs, Math.ceil(S / (2 * this.pool.n)))); const jobs = [];
    for (let a = 0; a < S; a += cs) { const b = Math.min(S, a + cs), dims = [b - a, L, W], put = r => { for (const k of out) { const w = r[k].length / (b - a); (res[k] ??= new Float32Array(w * S)).set(r[k], a * w); } };
      if (big) jobs.push(this.pool.net(this, name, E.slice(a * L * W, b * L * W), dims, out, y).then(put)); else put(await this.part(name, E.subarray(a * L * W, b * L * W), dims, out, y)); }
    await Promise.all(jobs); return res;
  }
  async encode(p, y, onProgress) {        // -> t (d, N, V), ebar (d, D); m1 and var (d, D), used by the explanation only
    const { N, d, A, B } = p, D = this.D, x = new Float32Array(N * d * 2);
    for (let j = 0; j < d; j++) for (let i = 0; i < N; i++) { x[(i * d + j) * 2] = A[j][i]; x[(i * d + j) * 2 + 1] = B[j][i]; }
    let E = (await this.run("cell", x, N, d, 2, ["O"])).O; const nb = this.small.blocks;
    const tr = (E, a, b) => { const o = new Float32Array(E.length); for (let i = 0; i < a; i++) for (let j = 0; j < b; j++) { const s = (i * b + j) * D, t = (j * a + i) * D; for (let k = 0; k < D; k++) o[t + k] = E[s + k]; } return o; };
    for (let k = 0; k < nb; k++) { E = (await this.run("row_" + k, E, N, d, D, ["O"])).O; onProgress?.((2 * k + 1) / (2 * nb)); E = tr(E, N, d); E = (await this.run("col_" + k, E, d, N, D, ["O"])).O; onProgress?.((2 * k + 2) / (2 * nb)); if (k < nb - 1) E = tr(E, d, N); }
    return this.run("head", E, d, N, D, ["t", "ebar", "m1", "var"], Float32Array.from(y));
  }
}
const lin = (W, x, b) => W.map((w, i) => { let s = b ? b[i] : 0; for (let k = 0; k < x.length; k++) s += w[k] * x[k]; return s; });
const sig = x => 1 / (1 + Math.exp(-x)), logsig = x => x > 0 ? -Math.log1p(Math.exp(-x)) : x - Math.log1p(Math.exp(x));
export const lse = a => { let m = -Infinity; for (const v of a) if (v > m) m = v; let s = 0; for (const v of a) s += Math.exp(v - m); return m + Math.log(s); };

export function views(net, p, enc) {      // -> W: V arrays (N x N, Float64), log weights
  const { N, d, A, B } = p, V = net.V, D = net.D, q = net.small, om = [], gbar = new Float64Array(D), sc = [];
  for (let j = 0; j < d; j++) { const e = enc.ebar.subarray(j * D, (j + 1) * D); for (let k = 0; k < D; k++) gbar[k] += e[k] / d; om.push(lin(q.b[0], e, q.b[1]).map(sig)); sc.push(lin(q.sel_c[0], e)[0]); }
  const c = lin(q.g[0], gbar, q.g[1]).map(v => Math.min(10, Math.max(.1, Math.exp(v)))), a0 = lin(q.sel_g[0], gbar, q.sel_g[1])[0], l = lse(sc);
  const key = new Map(), g = new Int32Array(N); for (let i = 0; i < N; i++) { let k = ""; for (let j = 0; j < d; j++) k += A[j][i] + "," + B[j][i] + ";"; if (!key.has(k)) key.set(k, i); g[i] = key.get(k); }
  const W = [], med = [], Dm = [], X = [], np = N * (N - 1) / 2; let same = null; for (let i = 0, q = 0; i < N; i++) for (let k = i + 1; k < N; k++, q++) if (g[i] === g[k]) (same ??= new Uint8Array(np))[q] = 1;
  for (let v = 0; v < V; v++) {
    const M = new Float64Array(N * N), T = new Float64Array(np), Y = new Float32Array(N * d); for (let i = 0; i < N; i++) for (let j = 0; j < d; j++) Y[i * d + j] = enc.t[(j * N + i) * V + v] * om[j][v];
    for (let i = 0, q = 0; i < N; i++) for (let k = i + 1; k < N; k++) { let s = 0; const a = i * d, b = k * d; for (let j = 0; j < d; j++) s += Math.abs(Y[a + j] - Y[b + j]); T[q++] = s; }
    const m = median(T, same); if (!(m > 0)) throw new Error("bandwidth"); med.push(m);
    for (let i = 0, q = 0; i < N; i++) for (let k = i + 1; k < N; k++, q++) M[i * N + k] = M[k * N + i] = Math.exp(-T[q] / (c[v] * m));
    W.push(M); Dm.push(T); X.push(Y);
  }
  return { W, Dm, X, med, c, om, same, lw0: logsig(a0), lwc: sc.map(s => logsig(-a0) + s - l) };
}
export function median(T, same) {         // lower median of the distances between different rows, by quickselect
  let a; if (same) { a = new Float64Array(T.length); let n = 0; for (let q = 0; q < T.length; q++) if (!same[q]) a[n++] = T[q]; a = a.subarray(0, n); } else a = T.slice();
  const k = (a.length - 1) >> 1; let lo = 0, hi = a.length - 1; while (lo < hi) { const p = a[(lo + hi) >> 1]; let i = lo, j = hi; while (i <= j) { while (a[i] < p) i++; while (a[j] > p) j--; if (i <= j) { const t = a[i]; a[i++] = a[j]; a[j--] = t; } } if (k <= j) hi = j; else if (k >= i) lo = i; else break; } return a[k];
}

// ---------------------------------------------------------------- statistics
const fall = (x, k) => { let r = 1; for (let j = 0; j < k; j++) r *= x - j; return r; };
export function form(P, N, m) {            // P: V upper triangles of weights -> scale, degrees, sums, permutation mean and Cholesky factor
  const V = P.length, n = N - m, np = N * (N - 1) / 2, sc = P.map(w => { let s = 0; for (let q = 0; q < np; q++) s += w[q]; return np / s; }), deg = P.map(() => new Float64Array(N)), S = sc.map(() => np);
  for (let v = 0; v < V; v++) { const w = P[v], o = deg[v], c = sc[v]; for (let i = 0, q = 0; i < N; i++) { let s = 0; for (let k = i + 1; k < N; k++, q++) { const x = w[q] * c; s += x; o[k] += x; } o[i] += s; } }
  const p = [2, 3, 4].map(k => fall(m, k) / fall(N, k)), q = [2, 3, 4].map(k => fall(n, k) / fall(N, k)), pm = m * (m - 1) * n * (n - 1) / fall(N, 4), G = Array.from({ length: 2 * V }, () => new Float64Array(2 * V));
  for (let u = 0; u < V; u++) for (let v = u; v < V; v++) { let a = 0, b = 0; const x = P[u], y = P[v]; for (let i = 0; i < np; i++) a += x[i] * y[i]; a *= sc[u] * sc[v]; for (let i = 0; i < N; i++) b += deg[u][i] * deg[v][i]; b -= 2 * a; const e = S[u] * S[v] - a - b;
    G[u][v] = G[v][u] = p[0] * a + p[1] * b + p[2] * e - p[0] * p[0] * S[u] * S[v]; G[V + u][V + v] = G[V + v][V + u] = q[0] * a + q[1] * b + q[2] * e - q[0] * q[0] * S[u] * S[v]; G[u][V + v] = G[V + v][u] = G[v][V + u] = G[V + u][v] = pm * e - p[0] * q[0] * S[u] * S[v]; }
  let md = 0; for (let i = 0; i < 2 * V; i++) md += G[i][i] / (2 * V);
  const chol = r => { const C = G.map(() => new Float64Array(2 * V)); for (let i = 0; i < 2 * V; i++) for (let j = 0; j <= i; j++) { let s = G[i][j] + (i === j ? r : 0); for (let k = 0; k < j; k++) s -= C[i][k] * C[j][k]; if (i === j) { if (!(s > 0)) return null; C[i][i] = Math.sqrt(s); } else C[i][j] = s / C[j][j]; } return C; };
  let C = null; for (const j of [0, 1e-3, 1e-2, 1e-1, 1]) if ((C = chol(1e-4 * md + 1e-8 + j * Math.abs(md)))) break; if (!C) throw new Error("cholesky");
  const mu = [...S.map(s => p[0] * s), ...S.map(s => q[0] * s)]; return { sc, deg, S, z(R) { const z = new Float64Array(2 * V); for (let i = 0; i < 2 * V; i++) { let s = R[i] - mu[i]; for (let k = 0; k < i; k++) s -= C[i][k] * z[k]; z[i] = s / C[i][i]; } return z; } };
}
const sq = z => { let t = 0; for (const v of z) t += v * v; return t; };
export function quadratic(W, N, m) {      // W: V full matrices -> T and z of any labelling
  const V = W.length, np = N * (N - 1) / 2, F = form(W.map(w => { const p = new Float64Array(np); for (let i = 0, q = 0; i < N; i++) for (let k = i + 1; k < N; k++) p[q++] = w[i * N + k]; return p; }), N, m);
  const z = l => { const one = []; for (let i = 0; i < N; i++) if (l[i]) one.push(i); const R = new Float64Array(2 * V);
    for (let v = 0; v < V; v++) { const w = W[v]; let r = 0, dg = 0; for (let a = 0; a < one.length; a++) { const i = one[a] * N; dg += F.deg[v][one[a]]; let s = 0; for (let b = a + 1; b < one.length; b++) s += w[i + one[b]]; r += s; } r *= F.sc[v]; R[v] = r; R[V + v] = F.S[v] - dg + r; } return F.z(R); };
  return { z, stat: l => sq(z(l)) };
}
export function tOfTriangles(P, N, m, l) { const V = P.length, F = form(P, N, m), R = new Float64Array(2 * V); for (let v = 0; v < V; v++) { const w = P[v]; let a = 0, b = 0; for (let i = 0, q = 0; i < N; i++) for (let k = i + 1; k < N; k++, q++) if (l[i] === l[k]) l[i] ? a += w[q] : b += w[q]; R[v] = a * F.sc[v]; R[V + v] = b * F.sc[v]; } return sq(F.z(R)); }
const cdfS = z => Math.exp(-1.2337141 / z) / Math.sqrt(z) * (2.00012 + (0.247105 - (0.0649821 - (0.0347962 - (0.0116720 - 0.00168691 * z) * z) * z) * z) * z);
const midS = z => Math.log(-Math.expm1(-Math.exp(1.0776 - (2.30695 - (0.43424 - (0.082433 - (0.008056 - 0.0003146 * z) * z) * z) * z) * z)));
const tailS = z => .5 * Math.log(3 / (Math.PI * z)) - z, GAP = Math.log1p(-cdfS(2)) - midS(2), CJ = midS(2.5) + GAP - tailS(2.5);
export const logsfAD = a => a <= 1e-3 ? 0 : a < 2 ? Math.log1p(-cdfS(a)) : a < 2.5 ? midS(a) + GAP : tailS(a) + CJ;
const LF = [0, 0, Math.log(2), Math.log(6), Math.log(24), Math.log(120)];
export const logsfChi = (t, V) => { const x = Math.max(0, t) / 2, a = []; for (let k = 0; k < V; k++) a.push(k * Math.log(Math.max(x, 1e-30)) - LF[k]); return lse(a) - x; };
export function adPrepare(p, m) {         // two-sample Anderson-Darling statistic of each column, ties by midranks
  const { N, d, B } = p, n = N - m, f = (N - 1) / N * (1 / m + 1 / n), cols = [];
  for (let j = 0; j < d; j++) { const u = B[j], o = Int32Array.from({ length: N }, (_, i) => i).sort((a, b) => u[a] - u[b]), end = [], Ba = [], w = [];
    for (let i = 0; i < N;) { let k = i; while (k + 1 < N && u[o[k + 1]] === u[o[i]]) k++; const l = k - i + 1, b = i + l / 2, den = b * (N - b) - N * l / 4; end.push(k + 1); Ba.push(b); w.push(den > 0 ? l / N / den : 0); i = k + 1; }
    cols.push({ o, end, Ba, w }); }
  return (l, j) => { const { o, end, Ba, w } = cols[j]; let c = 0, i = 0, s = 0; for (let k = 0; k < end.length; k++) { const b = c; for (; i < end[k]; i++) c += l[o[i]]; const q = N * (c + b) / 2 - m * Ba[k]; s += q * q * w[k]; } return s * f; };
}

export async function prepare(net, Z, lab, onProgress) {
  const m = lab.reduce((a, b) => a + b, 0);
  const p = preprocess(Z), enc = await net.encode(p, lab, f => onProgress?.("network", f)), vw = views(net, p, enc), Q = quadratic(vw.W, p.N, m), ad = adPrepare(p, m), d = p.d;
  return { p, m, enc, vw, Q, ad, one(l) { const T = Q.stat(l), a = new Float64Array(d + 1), A = new Float64Array(d); a[d] = vw.lw0 - logsfChi(T, net.V); for (let j = 0; j < d; j++) { A[j] = ad(l, j); a[j] = vw.lwc[j] - logsfAD(A[j]); } return { T, sel: lse(a), A }; } };
}
export async function scoreAll(net, Z, labs, onProgress) { const q = await prepare(net, Z, labs[0], onProgress); return labs.map(l => q.one(l).sel); }
const shuffle = (l, r) => { for (let i = l.length - 1; i > 0; i--) { const k = r.int(i + 1), t = l[i]; l[i] = l[k]; l[k] = t; } return l; };

// p-value of every column: relabelling stops once h statistics are at least as large (Besag and Clifford 1991), so few columns need many
export function columnTests(ad, A, l0, r, { h = 20, max = 99999, onProgress } = {}) {
  const d = A.length, g = new Int32Array(d), P = new Float64Array(d).fill(NaN), l = l0.slice(); let live = Array.from({ length: d }, (_, j) => j), b = 0;
  while (live.length && b < max) { shuffle(l, r); b++; live = live.filter(j => { if (ad(l, j) >= A[j] * (1 - 1e-9)) g[j]++; if (g[j] < h) return true; P[j] = h / b; return false; }); if (b % 2000 === 0) onProgress?.("columns", b / max); }
  for (const j of live) P[j] = (g[j] + 1) / (b + 1); return Array.from(P);
}
export function holm(P) { const o = P.map((_, i) => i).sort((a, b) => P[a] - P[b]), out = []; let c = 0; o.forEach((j, k) => { c = Math.max(c, Math.min(1, (P.length - k) * P[j])); out[j] = c; }); return out; }

export async function twins(net, Z, lab, { B = 999, seed = 1, labs = null, columns = false, keep = false, onProgress } = {}) {
  const l0 = Uint8Array.from(lab), m = l0.reduce((a, b) => a + b, 0), st = await prepare(net, Z, l0, onProgress), { p, vw, ad, one } = st, { N, d } = p, r = rng(seed), l = l0.slice(), perm = [], o = one(l0); let ge = 0, geT = 0;
  for (let b = 0; b < B; b++) { const s = one(labs ? labs[b] : shuffle(l, r)); perm.push(s.sel); if (s.sel >= o.sel - 1e-9 * Math.abs(o.sel)) ge++; if (s.T >= o.T - 1e-9 * Math.abs(o.T)) geT++; if (b % 50 === 49) onProgress?.("relabel", (b + 1) / B); }
  const out = { p: (1 + ge) / (B + 1), pT: (1 + geT) / (B + 1), T: o.T, sel: o.sel, w0: Math.exp(vw.lw0), perm, kept: p.kept, A: Array.from(o.A), N, m, d, B }; if (keep) out.state = st;
  if (columns) { out.colP = columnTests(ad, o.A, l0, rng(seed + 1), { max: Math.min(199999, Math.max(9999, 100 * d)), onProgress }); out.colAdj = holm(out.colP); }
  return out;
}
