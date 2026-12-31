// CSV text -> rows, and rows -> numbers with labels. No library, nothing is sent anywhere.
export function parse(text, T = null) {
  if (text.charCodeAt(0) === 0xFEFF) text = text.slice(1); const first = text.slice(0, (text + "\n").indexOf("\n")), sep = [",", ";", "\t"].map(s => [s, first.split(s).length]).sort((a, b) => b[1] - a[1])[0][0];
  const rows = []; let r = [], v = "", q = false; for (let i = 0; i < text.length; i++) { const c = text[i]; if (q) { if (c === '"') { if (text[i + 1] === '"') { v += '"'; i++; } else q = false; } else v += c; } else if (c === '"' && v === "") q = true; else if (c === sep) { r.push(v.trim()); v = ""; } else if (c === "\n" || c === "\r") { if (c === "\r" && text[i + 1] === "\n") i++; r.push(v.trim()); v = ""; if (r.length > 1 || r[0] !== "") rows.push(r); r = []; } else v += c; }
  if (v !== "" || r.length) { r.push(v.trim()); rows.push(r); } if (sep !== ",") for (const x of rows) x.forEach((v, j) => { if (/^[-+]?\d+,\d+$/.test(v)) x[j] = v.replace(",", "."); });      // decimal commas
  return table(rows, T);
}
function table(rows, T) {      // rows of text, the header first
  T ??= FALL; if (rows.length < 3) throw new Error(T.few); const seen = new Map(), head = rows.shift().map((h, i) => { h ||= "column " + (i + 1); const k = seen.get(h) || 0; seen.set(h, k + 1); return k ? `${h} (${k + 1})` : h; }); if (head.length < 2) throw new Error(T.one);
  const bad = rows.findIndex(x => x.length !== head.length); if (bad >= 0) throw new Error(T.bad(bad + 2, rows[bad].length, head.length)); return { head, rows };
}
// the first sheet of an Excel file: a zip archive of XML files, read with what the browser has
export async function sheet(buf, T = null) {
  T ??= FALL; const d = new DataView(buf), u8 = new Uint8Array(buf), dec = new TextDecoder(), files = new Map(); let e = buf.byteLength - 22; while (e >= 0 && d.getUint32(e, true) !== 0x06054b50) e--; if (e < 0) throw new Error(T.xls);
  for (let k = d.getUint16(e + 10, true), p = d.getUint32(e + 16, true); k > 0; k--) { const n = d.getUint16(p + 28, true); files.set(dec.decode(u8.subarray(p + 46, p + 46 + n)), [d.getUint16(p + 10, true), d.getUint32(p + 20, true), d.getUint32(p + 42, true)]); p += 46 + n + d.getUint16(p + 30, true) + d.getUint16(p + 32, true); }
  const xml = async f => { if (!files.has(f)) return null; const [m, size, at] = files.get(f), s = at + 30 + d.getUint16(at + 26, true) + d.getUint16(at + 28, true), raw = u8.subarray(s, s + size); return new DOMParser().parseFromString(m ? await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).text() : dec.decode(raw), "text/xml"); };
  const tag = (x, t) => [...x.getElementsByTagNameNS("*", t)], text = x => tag(x, "t").filter(t => t.parentNode.localName !== "rPh").map(t => t.textContent).join(""), book = await xml("xl/workbook.xml"), rel = await xml("xl/_rels/workbook.xml.rels"), str = await xml("xl/sharedStrings.xml"); if (!book) throw new Error(T.xls);
  const id = [...tag(book, "sheet")[0].attributes].find(a => a.localName === "id" && a.prefix)?.value, to = rel && tag(rel, "Relationship").find(r => r.getAttribute("Id") === id)?.getAttribute("Target"), S = await xml(to ? to.startsWith("/") ? to.slice(1) : "xl/" + to : "xl/worksheets/sheet1.xml"); if (!S) throw new Error(T.xls);
  const words = str ? tag(str, "si").map(text) : [], col = r => { let c = 0; for (const x of r) { const k = x.charCodeAt(0); if (k < 65) break; c = 26 * c + k - 64; } return c - 1; };
  let rows = tag(S, "row").map(r => { const o = []; let j = -1; for (const c of tag(r, "c")) { const a = c.getAttribute("r"), t = c.getAttribute("t"), v = tag(c, "v")[0]?.textContent ?? ""; j = a ? col(a) : j + 1; o[j] = (t === "s" ? words[+v] ?? "" : t === "inlineStr" ? text(c) : t === "e" ? "" : v).trim(); } return Array.from(o, v => v ?? ""); }).filter(r => r.some(v => v !== ""));
  let w = Math.max(0, ...rows.map(r => r.findLastIndex(v => v !== "") + 1)); rows = rows.map(r => Array.from({ length: w }, (_, j) => r[j] ?? "")); return table(rows, T);
}
// one file per sample: the columns that the files share, and one more column with the file's name
export function join(tabs, names, T = null) {
  T ??= FALL; const head = tabs[0].head.filter(h => tabs.every(t => t.head.includes(h))); if (!head.length) throw new Error(T.share); const at = tabs.map(t => head.map(h => t.head.indexOf(h))); let f = "file"; while (head.includes(f)) f += "_";
  return { head: [f, ...head], rows: tabs.flatMap((t, k) => t.rows.map(r => [names[k], ...at[k].map(j => r[j])])) };
}
const FALL = new Proxy({}, { get: (_, k) => Object.assign((...a) => `${k} ${a.join(" ")}`, { toString: () => k }) });    // without a page (tests) the messages are their keys
export const MISS = new Set(["", "NA", "N/A", "#N/A", "NaN", "nan", "NULL", "null", "None", "."]);
export function build(tab, g, a, b, cells = 2e5, T = null) {      // cells: the largest number of rows times variables that the browser can take
  T ??= FALL; const notes = []; let rows = tab.rows.filter(r => r[g] === a || r[g] === b); const names = [], get = [], used = [], skip = [], holes = [], count = []; const pick = (j, n, f) => { names.push(n); get.push(f); if (used.at(-1) !== j) used.push(j); };
  tab.head.forEach((h, j) => { if (j === g) return; const v = rows.map(r => r[j]).filter(x => !MISS.has(x)); if (!v.length) return skip.push(h); if (v.length < .8 * rows.length) return holes.push(h);      // these rules look at both samples together, so the test keeps its level
    if (v.every(x => Number.isFinite(+x))) { const all = new Set(tab.rows.map(r => r[j])); if (all.size === tab.rows.length && all.size > 20) { let lo = Infinity, hi = -Infinity, whole = true; for (const x of all) { const k = +x; whole &&= /^\d+$/.test(x); lo = Math.min(lo, k); hi = Math.max(hi, k); } if (whole && hi - lo === all.size - 1) return count.push(h); } return pick(j, h, r => +r[j]); }
    const l = [...new Set(v)].sort(); if (l.length > 10) return skip.push(h); for (const x of l.length === 2 ? l.slice(1) : l) pick(j, `${h} = ${x}`, r => r[j] === x ? 1 : 0); });
  const list = l => T.list(l.slice(0, 5).join(", "), Math.max(0, l.length - 5));
  if (!names.length) throw new Error(T.none); if (names.length > 1000) throw new Error(T.wide(names.length.toLocaleString())); const maxN = Math.min(1000, Math.floor(cells / names.length)); if (maxN < 100) throw new Error(T.gpu(names.length, cells / 100));
  const full = rows.filter(r => used.every(j => !MISS.has(r[j]))); if (full.length < rows.length) notes.push(T.miss(rows.length - full.length)); rows = full; if (skip.length) notes.push(T.skip(list(skip))); if (holes.length) notes.push(T.holes(list(holes))); if (count.length) notes.push(T.count(list(count)));
  if (rows.length > maxN) { notes.push(T.sub(maxN.toLocaleString(), rows.length.toLocaleString())); let s = 12345; const u = () => (s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff) / 0x7fffffff; rows = rows.map(r => [u(), r]).sort((p, q) => p[0] - q[0]).slice(0, maxN).map(p => p[1]); }
  const lab = rows.map(r => r[g] === a ? 1 : 0), n1 = lab.reduce((p, q) => p + q, 0), n2 = lab.length - n1; if (n1 < 5 || n2 < 5) throw new Error(T.min(n1, n2)); return { Z: rows.map(r => get.map(f => f(r))), lab, names, n1, n2, notes };
}
