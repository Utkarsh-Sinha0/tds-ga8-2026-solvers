import json, urllib.request, urllib.error, hmac, hashlib, os, random, string

LEDGER = "https://tds-ga8-ledger.quiet-cloud-9k4m2.workers.dev"
MERKLE = "https://tds-ga8-merkle.quiet-cloud-9k4m2.workers.dev"
LEDGER_KEY = "ed34cf521821278820ba7ce93f7ea7d211b13f091542034c9bb9f3c3ed442e8d"
MERKLE_KEY = "781960538dc53c9856c940a4283d0922d7a59b898f282895d9dda361e6c734e7"


def req(url, data=None, method=None):
    hdr = {"User-Agent": "Mozilla/5.0"}
    if data is not None:
        data = json.dumps(data).encode()
        hdr["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=data, headers=hdr, method=method)
    try:
        rr = urllib.request.urlopen(r, timeout=30)
        return rr.status, rr.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


# ---------- LEDGER ----------
print("== LEDGER ==")
for n in ["abc", "123", ""]:
    st, b = req(LEDGER + "/attest?nonce=" + n)
    exp = hmac.new(LEDGER_KEY.encode(), n.encode(), hashlib.sha256).hexdigest()
    print("attest", repr(n), st, json.loads(b).get("proof") == exp)
rid = "test-" + "".join(random.choices(string.ascii_lowercase, k=8))
ops = [
    ("k1", "ACC_A", 100),
    ("k2", "ACC_B", -15),
    ("k1", "ACC_A", 100),  # exact duplicate
    ("k2", "ACC_C", 999),  # tampered body for existing key k2
    ("k3", "ACC_A", -30),
    ("k4", "ACC_B", 5),
    ("k3", "ACC_A", -30),  # duplicate k3
]
for key, acct, delta in ops:
    st, b = req(
        LEDGER + "/apply",
        {"run_id": rid, "key": key, "op": {"account": acct, "delta": delta}},
    )
    print("apply", key, acct, delta, "->", st, b.strip())
st, b = req(LEDGER + "/state?run_id=" + rid)
print("state ->", st, b.strip())
print("expected: ACC_A=70, ACC_B=-10")
# sanity: unknown run
st, b = req(LEDGER + "/state?run_id=nonexistent-xyz")
print("empty run state ->", st, b.strip())

# ---------- MERKLE ----------
print("== MERKLE ==")
st, b = req(MERKLE + "/attest?nonce=hello")
print(
    "attest",
    st,
    json.loads(b).get("proof")
    == hmac.new(MERKLE_KEY.encode(), b"hello", hashlib.sha256).hexdigest(),
)


def leaf_hash(data: str) -> bytes:
    return hashlib.sha256(b"\x00" + data.encode("utf-8")).digest()


def mth(leaves):
    n = len(leaves)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return leaves[0]
    k = 1
    while k * 2 < n:
        k *= 2
    return hashlib.sha256(b"\x01" + mth(leaves[:k]) + mth(leaves[k:])).digest()


def audit(m, leaves):
    n = len(leaves)
    if n == 1:
        return []
    k = 1
    while k * 2 < n:
        k *= 2
    if m < k:
        return audit(m, leaves[:k]) + [mth(leaves[k:])]
    else:
        return audit(m - k, leaves[k:]) + [mth(leaves[:k])]


def verify_inclusion(leaf, index, size, path, root):
    # RFC 6962 inclusion proof verification
    fn = index
    sn = size - 1
    r = leaf
    for p in path:
        if sn == 0:
            return False
        if (fn & 1) or (fn == sn):
            r = hashlib.sha256(b"\x01" + p + r).digest()
            while not (fn & 1) and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            r = hashlib.sha256(b"\x01" + r + p).digest()
        fn >>= 1
        sn >>= 1
    return sn == 0 and r == root


rid = "mtest-" + "".join(random.choices(string.ascii_lowercase, k=8))
st, b = req(MERKLE + "/reset", {"run_id": rid})
print("reset", st, b.strip())
data = ["hello", "wörld ✓", "", "x" * 50] + ["entry-%d" % i for i in range(13)]
leaves = []
for i, d in enumerate(data):
    st, b = req(MERKLE + "/append", {"run_id": rid, "data": d})
    j = json.loads(b)
    leaves.append(leaf_hash(d))
    root = mth(leaves)
    ok_root = j.get("root") == root.hex()
    ok_leaf = j.get("leaf_hash") == leaves[-1].hex()
    ok_idx = j.get("index") == i
    if not (ok_root and ok_leaf and ok_idx):
        print("APPEND MISMATCH", i, st, b[:200], root.hex(), leaves[-1].hex())
print("all appends checked, n =", len(data))
final_root = mth(leaves)
allok = True
for i in range(len(data)):
    st, b = req(MERKLE + f"/proof?run_id={rid}&index={i}")
    j = json.loads(b)
    path = [bytes.fromhex(h) for h in j["audit_path"]]
    exp_path = audit(i, leaves)
    ok_p = [x.hex() for x in exp_path] == j["audit_path"]
    ok_v = verify_inclusion(leaves[i], i, len(leaves), path, final_root)
    if not (
        ok_p
        and ok_v
        and j["root"] == final_root.hex()
        and j["leaf_hash"] == leaves[i].hex()
    ):
        allok = False
        print("PROOF MISMATCH", i, ok_p, ok_v, j)
print("all proofs verified:", allok)
st, b = req(MERKLE + f"/proof?run_id={rid}&index={len(data)}")
print("out of range ->", st, b.strip()[:120])
st, b = req(MERKLE + f"/proof?run_id={rid}&index=-1")
print("negative ->", st, b.strip()[:120])
# fresh run after reset gives empty root
st, b = req(MERKLE + "/reset", {"run_id": rid})
print("reset2", st, b.strip())
st, b = req(MERKLE + f"/proof?run_id={rid}&index=0")
print("proof empty ->", st, b.strip()[:120])
