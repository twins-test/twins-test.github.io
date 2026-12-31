// Runs the network and the test away from the page, so the page stays responsive. Nothing leaves this computer: the only requests are for the files of the network.
import { Net, twins, scoreAll } from "./engine.js"; import { explain } from "./explain.js";
const ONE = globalThis.ONE, at = f => new URL(f, self.location).href, file = async f => { if (ONE) return ONE.files[f]; const r = await fetch(at(f)); if (!r.ok) throw new Error("file " + f); return r.arrayBuffer(); }, opt = new URLSearchParams(ONE ? ONE.search : self.location.search), cores = navigator.hardwareConcurrency || 4; let ort = null, ep = null, pool = null, last = null; const nets = {};
const place = x => { ort.env.wasm.numThreads = 1; if (ONE) ort.env.wasm.wasmBinary = ONE.files[`vendor/ort-wasm-simd-threaded${x}.wasm`]; else ort.env.wasm.wasmPaths = at("vendor/"); };      // ONE: see build/single.mjs
async function wasm() { ort = ONE ? ONE.cpu : await import(at("vendor/ort.wasm.min.mjs")); ep = "wasm"; place(""); }
async function runtime() {
  if (ort) return; let gpu = null; try { gpu = opt.get("cpu") ? null : await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }); } catch {}
  if (gpu) { ort = ONE ? ONE.gpu : await import(at("vendor/ort.webgpu.min.mjs")); ep = "webgpu"; place(".asyncify"); } else await wasm();
}
class Pool {                              // helpers share chunks of the network and columns of the explanation
  constructor(n) { this.n = n; this.id = 0; this.calls = new Map(); this.wait = []; this.w = Array.from({ length: n }, (_, i) => { const w = ONE ? ONE.ports[i] : new Worker(at("helper.js"), { type: "module" }); w.busy = false; w.onmessage = ({ data: m }) => { const c = this.calls.get(m.id); this.calls.delete(m.id); if (!c.all) { w.busy = false; this.next(); } m.error ? c.no(new Error(m.error)) : c.yes(m.r); }; w.onerror = e => { for (const c of this.calls.values()) c.no(new Error(e.message || "helper")); this.calls.clear(); }; return w; }); this.loaded = {}; }
  post(w, q, all) { return new Promise((yes, no) => { const id = ++this.id; this.calls.set(id, { yes, no, all }); w.postMessage({ id, ...q }); }); }
  next() { while (this.wait.length) { const w = this.w.find(v => !v.busy); if (!w) return; w.busy = true; const [q, yes, no] = this.wait.shift(); this.post(w, q).then(yes, no); } }
  do(q) { return new Promise((yes, no) => { this.wait.push([q, yes, no]); this.next(); }); }
  all(q) { return Promise.all(this.w.map(w => this.post(w, q, true))); }
  async net(net, name, E, dims, out, y) { await (this.loaded[net.name] ??= this.all({ kind: "load", net: net.name, wasm: ONE?.files["vendor/ort-wasm-simd-threaded.wasm"], bufs: { ...Object.fromEntries(Object.entries(net.bufs).map(([k, v]) => [k + ".onnx", v])), "small.json": new TextEncoder().encode(JSON.stringify(net.small)) } })); return this.do({ kind: "net", net: net.name, name, E, dims, out, y }); }
  share(data) { const ready = this.all({ kind: "share", data }), h = async (kind, q) => { await ready; return this.do({ kind, ...q }); }; h.end = () => this.all({ kind: "share", data: null }); return h; }
}
const helpers = () => { if (pool === null) { let n = opt.get("helpers") ? +opt.get("helpers") : (navigator.deviceMemory || 8) < 4 ? 2 : Math.min(6, Math.max(1, cores - 2)); try { if (ONE) n = Math.min(n, ONE.ports.length); pool = n > 1 ? new Pool(n) : false; } catch { pool = false; } } return pool || null; };
async function net(name, say) {
  await runtime();
  const make = async () => { const n = new Net(ort, f => file(`model/${name}/${f}`), { executionProviders: [ep], logSeverityLevel: 3 }); n.name = name; await n.load(f => say("load", f)); return n; };
  return nets[name] ??= make().catch(async e => { if (ep !== "webgpu") throw e; await wasm(); return make(); }).catch(e => { nets[name] = null; throw e; });
}
async function heads(n) { if (n.ex) return; const f = k => file(`model/${n.name}/${k}`), [a, b, c] = await Promise.all(["explain.json", "types.onnx", "index.onnx"].map(f)), o = { executionProviders: ["wasm"], logSeverityLevel: 3 }; n.types = await ort.InferenceSession.create(new Uint8Array(b), o); n.index = await ort.InferenceSession.create(new Uint8Array(c), o); n.ex = JSON.parse(new TextDecoder().decode(a)); }
let queue = Promise.resolve();
self.onmessage = ({ data: q }) => { queue = queue.then(async () => { const say = (stage, f) => self.postMessage({ id: q.id, stage, f });
  try { await runtime(); if (q.type === "probe") { const h = ep === "wasm" ? helpers()?.n || 1 : 0; return self.postMessage({ id: q.id, ok: { ep, h } }); }
    const t = performance.now(), r = { ep };
    if (q.type === "explain") { if (!last) throw new Error("no test"); const { n, st, Z, lab, one } = last; await heads(n); const x = await explain(n, Z, lab, st, one, { pool: helpers(), onProgress: say }); delete x.tok; r.x = x; last = null; }
    else { const n = await net(q.net || "L", say), t1 = performance.now(); n.pool = ep === "wasm" && (q.type === "test") ? helpers() : null; if (q.type === "score") r.scores = await scoreAll(n, q.Z, q.labs, say); else { const o = await twins(n, q.Z, q.lab, { B: q.B, columns: true, keep: true, seed: q.seed || 1, onProgress: say }), m = q.lab.reduce((a, b) => a + b, 0); last = null; if (o.p <= .05 && n.name === "L" && Math.min(m, q.lab.length - m) >= 8) { last = { n, st: o.state, Z: q.Z, lab: q.lab, one: { T: o.T, sel: o.sel, A: o.A } }; r.more = true; } delete o.state; Object.assign(r, o); } r.ms = performance.now() - t1; return self.postMessage({ id: q.id, ok: r }); }
    r.ms = performance.now() - t; self.postMessage({ id: q.id, ok: r }); } catch (e) { self.postMessage({ id: q.id, error: String(e?.message || e) }); } }); };
