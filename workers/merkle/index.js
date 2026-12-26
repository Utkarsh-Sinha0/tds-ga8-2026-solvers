const ATTEST_KEY = "781960538dc53c9856c940a4283d0922d7a59b898f282895d9dda361e6c734e7";
const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
  "Access-Control-Allow-Headers": "*",
};
const enc = new TextEncoder();
function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), { status, headers: { "content-type": "application/json", ...CORS } });
}
async function hmacHex(key, msg) {
  const k = await crypto.subtle.importKey("raw", enc.encode(key), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const sig = await crypto.subtle.sign("HMAC", k, enc.encode(msg));
  return [...new Uint8Array(sig)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
function toHex(u8) {
  return [...u8].map((b) => b.toString(16).padStart(2, "0")).join("");
}
function concatBytes(parts) {
  let len = 0;
  for (const p of parts) len += p.length;
  const out = new Uint8Array(len);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
async function sha256(bytes) {
  return new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
}
async function hashLeaf(dataStr) {
  return await sha256(concatBytes([new Uint8Array([0]), enc.encode(dataStr)]));
}
async function hashNode(l, r) {
  return await sha256(concatBytes([new Uint8Array([1]), l, r]));
}
function largestPow2Below(n) {
  let k = 1;
  while ((k << 1) < n) k <<= 1;
  return k;
}
async function mth(leaves) {
  const n = leaves.length;
  if (n === 0) return await sha256(new Uint8Array(0));
  if (n === 1) return leaves[0];
  const k = largestPow2Below(n);
  const L = await mth(leaves.slice(0, k));
  const R = await mth(leaves.slice(k));
  return await hashNode(L, R);
}
async function auditPath(m, leaves) {
  const n = leaves.length;
  if (n === 1) return [];
  const k = largestPow2Below(n);
  if (m < k) {
    const sub = await auditPath(m, leaves.slice(0, k));
    const sib = await mth(leaves.slice(k));
    return [...sub, sib];
  } else {
    const sub = await auditPath(m - k, leaves.slice(k));
    const sib = await mth(leaves.slice(0, k));
    return [...sub, sib];
  }
}
async function loadLeaves(env, run_id) {
  const rs = await env.DB.prepare("SELECT data FROM merkle_entries WHERE run_id = ? ORDER BY idx ASC").bind(run_id).all();
  const rows = rs.results || [];
  const leaves = [];
  for (const r of rows) leaves.push(await hashLeaf(r.data));
  return leaves;
}
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    let path = url.pathname.replace(/\/+$/, "");
    if (path === "") path = "/";
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
    try {
      if (path === "/attest" && request.method === "GET") {
        const nonce = url.searchParams.get("nonce") ?? "";
        return json({ proof: await hmacHex(ATTEST_KEY, nonce) });
      }
      if (path === "/reset" && request.method === "POST") {
        let body; try { body = await request.json(); } catch { return json({ error: "bad json" }, 400); }
        const run_id = String(body.run_id ?? "");
        if (!run_id) return json({ error: "missing run_id" }, 400);
        await env.DB.prepare("DELETE FROM merkle_entries WHERE run_id = ?").bind(run_id).run();
        return json({ ok: true });
      }
      if (path === "/append" && request.method === "POST") {
        let body; try { body = await request.json(); } catch { return json({ error: "bad json" }, 400); }
        const run_id = String(body.run_id ?? "");
        if (!run_id) return json({ error: "missing run_id" }, 400);
        let data = body.data;
        if (typeof data !== "string") data = data === undefined || data === null ? "" : String(data);
        const maxRow = await env.DB.prepare("SELECT COALESCE(MAX(idx) + 1, 0) AS next_idx FROM merkle_entries WHERE run_id = ?").bind(run_id).first();
        const idx = maxRow ? Number(maxRow.next_idx) : 0;
        await env.DB.prepare("INSERT INTO merkle_entries (run_id, idx, data) VALUES (?, ?, ?)").bind(run_id, idx, data).run();
        const leaves = await loadLeaves(env, run_id);
        const root = await mth(leaves);
        return json({ index: idx, leaf_hash: toHex(leaves[idx]), root: toHex(root) });
      }
      if (path === "/proof" && request.method === "GET") {
        const run_id = url.searchParams.get("run_id") ?? "";
        const indexStr = url.searchParams.get("index");
        const index = Number(indexStr);
        if (!run_id || indexStr === null || !Number.isInteger(index)) return json({ error: "bad request" }, 400);
        const leaves = await loadLeaves(env, run_id);
        if (index < 0 || index >= leaves.length) return json({ error: "index out of range" }, 400);
        const root = await mth(leaves);
        const pathHex = (await auditPath(index, leaves)).map(toHex);
        return json({ leaf_hash: toHex(leaves[index]), root: toHex(root), audit_path: pathHex });
      }
      return json({ error: "not found" }, 404);
    } catch (e) {
      return json({ error: String((e && e.stack) || e) }, 500);
    }
  },
};
