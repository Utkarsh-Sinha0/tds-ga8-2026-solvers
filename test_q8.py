import json, urllib.request, urllib.error, random, hmac, hashlib

URL = "https://tds-ga8-codebreaker.quiet-cloud-9k4m2.workers.dev"
KEY = "14d8c317500a8c7dbc6807cfc9c26be0a9fa0114e8dcd7c7ad9a84c8bf38a24a"


def post(path, obj):
    data = json.dumps(obj).encode()
    r = urllib.request.Request(
        URL + path,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
    )
    rr = urllib.request.urlopen(r, timeout=30)
    return json.loads(rr.read())


def get(path):
    rr = urllib.request.urlopen(
        urllib.request.Request(URL + path, headers={"User-Agent": "Mozilla/5.0"}),
        timeout=30,
    )
    return json.loads(rr.read())


print(
    "attest:",
    get("/attest?nonce=x7")["proof"]
    == hmac.new(KEY.encode(), b"x7", hashlib.sha256).hexdigest(),
)


def fb(g, s):
    b = sum(1 for i in range(4) if g[i] == s[i])
    c = sum(1 for x in g if x in s) - b
    return b, c


import itertools

allp = list(itertools.permutations(range(10), 4))
random.seed(1)
sample = random.sample(allp, 60)
results = []
for secret in sample:
    secret = list(secret)
    history = []
    for turn in range(1, 13):
        resp = post(
            "/guess",
            {
                "game_id": "test123",
                "spec": {"length": 4, "symbols": list(range(10)), "distinct": True},
                "history": history,
            },
        )
        g = resp.get("guess")
        if not (
            isinstance(g, list)
            and len(g) == 4
            and len(set(g)) == 4
            and all(isinstance(x, int) and 0 <= x < 10 for x in g)
        ):
            results.append(("BADGUESS", secret, turn, resp))
            break
        b, c = fb(g, secret)
        if g == secret:
            results.append(turn)
            break
        history.append({"guess": g, "bulls": b, "cows": c})
    else:
        results.append(("FAIL", secret))
from collections import Counter

print(
    "games:",
    len(results),
    "hist:",
    dict(sorted(Counter(results).items(), key=lambda kv: str(kv[0]))),
)
worst = max(r for r in results if isinstance(r, int))
print("worst:", worst)
