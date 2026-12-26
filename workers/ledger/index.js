const ATTEST_KEY = "ed34cf521821278820ba7ce93f7ea7d211b13f091542034c9bb9f3c3ed442e8d";
const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
  "Access-Control-Allow-Headers": "*",
};
function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), { status, headers: { "content-type": "application/json", ...CORS } });
}
async function hmacHex(key, msg) {
  const enc = new TextEncoder();
  const k = await crypto.subtle.importKey("raw", enc.encode(key), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const sig = await crypto.subtle.sign("HMAC", k, enc.encode(msg));
  return [...new Uint8Array(sig)].map((b) => b.toString(16).padStart(2, "0")).join("");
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
      if (path === "/apply" && request.method === "POST") {
        let body;
        try { body = await request.json(); } catch { return json({ error: "bad json" }, 400); }
        const run_id = String(body.run_id ?? "");
        const key = String(body.key ?? "");
        const op = body.op || {};
        const account = String(op.account ?? "");
        const delta = Number(op.delta);
        if (!run_id || !key || !account || !Number.isFinite(delta)) return json({ error: "bad request" }, 400);
        const ins = await env.DB.prepare(
          "INSERT OR IGNORE INTO ledger_keys (run_id, key, account, delta) VALUES (?, ?, ?, ?)"
        ).bind(run_id, key, account, delta).run();
        const applied = (ins.meta && ins.meta.changes) ? ins.meta.changes > 0 : false;
        if (applied) {
          await env.DB.prepare(
            "INSERT INTO ledger_balances (run_id, account, balance) VALUES (?, ?, ?) ON CONFLICT(run_id, account) DO UPDATE SET balance = balance + excluded.balance"
          ).bind(run_id, account, delta).run();
        }
        const row = await env.DB.prepare("SELECT account FROM ledger_keys WHERE run_id = ? AND key = ?").bind(run_id, key).first();
        const acct = row ? row.account : account;
        const bal = await env.DB.prepare("SELECT balance FROM ledger_balances WHERE run_id = ? AND account = ?").bind(run_id, acct).first();
        return json({ balance: bal ? bal.balance : 0, applied: applied });
      }
      if (path === "/state" && request.method === "GET") {
        const run_id = url.searchParams.get("run_id") ?? "";
        const rs = await env.DB.prepare("SELECT account, balance FROM ledger_balances WHERE run_id = ?").bind(run_id).all();
        const balances = {};
        for (const r of rs.results || []) balances[r.account] = r.balance;
        return json({ balances });
      }
      return json({ error: "not found" }, 404);
    } catch (e) {
      return json({ error: String((e && e.stack) || e) }, 500);
    }
  },
};
