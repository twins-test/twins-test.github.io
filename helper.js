// One of several helpers: runs a chunk of the network (without a graphics card) or a part of the explanation.
import { Net } from "./engine.js"; import { dropColumns, contrastOne } from "./explain.js";
const ONE = globalThis.ONE, me = ONE ? ONE.port : self, at = f => new URL(f, self.location).href; let ort = null; const nets = {}; let shared = null;
me.onmessage = async ({ data: q }) => { try { let r = 1;
  if (q.kind === "load") { if (!ort) { ort = ONE ? ONE.cpu : await import(at("vendor/ort.wasm.min.mjs")); if (ONE) ort.env.wasm.wasmBinary = q.wasm; else ort.env.wasm.wasmPaths = at("vendor/"); ort.env.wasm.numThreads = 1; } const n = nets[q.net] = new Net(ort, async f => q.bufs[f], { executionProviders: ["wasm"], logSeverityLevel: 3 }); await n.load(); n.bufs = null; }
  else if (q.kind === "net") r = await nets[q.net].part(q.name, q.E, q.dims, q.out, q.y); else if (q.kind === "share") shared = q.data; else if (q.kind === "drop") r = dropColumns(shared.prep, q.a, q.b); else if (q.kind === "contrast") r = contrastOne(shared.C, q.l);
  me.postMessage({ id: q.id, r }); } catch (e) { me.postMessage({ id: q.id, error: String(e?.message || e) }); } };
