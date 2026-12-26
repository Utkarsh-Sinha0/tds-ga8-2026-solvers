import json, sys, os, urllib.request, urllib.error, urllib.parse

BASE = os.path.dirname(os.path.abspath(__file__))
state_path = os.path.join(BASE, "q5_state.json")
urls = json.load(open(os.path.join(BASE, "urls.json")))
u = urllib.parse.urlparse(urls["burn"])
qs = urllib.parse.parse_qs(u.query)
email = qs["email"][0]
quizSign = qs["quizSign"][0]
token = open(os.path.join(BASE, ".secrets", "aipipe_token.txt")).read().strip()

if not os.path.exists(state_path):
    r = urllib.request.urlopen(
        urllib.request.Request(
            "https://exam.sanand.workers.dev/spec/?"
            + urllib.parse.urlencode({"email": email, "quizSign": quizSign}),
            headers={"User-Agent": "Mozilla/5.0"},
        )
    )
    d = json.loads(r.read())
    state = {
        "session": d["session"],
        "remaining": d["ask_budget"],
        "receipts": {},
        "log": [],
    }
else:
    state = json.load(open(state_path))

question = sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read().strip()
if state["remaining"] <= 0:
    print("NO BUDGET LEFT", state["remaining"])
    sys.exit(1)
body = json.dumps(
    {
        "email": email,
        "quizSign": quizSign,
        "question": question,
        "session": state["session"],
    }
).encode()
req = urllib.request.Request(
    "https://exam.sanand.workers.dev/specAsk",
    data=body,
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + token,
        "User-Agent": "Mozilla/5.0",
    },
)
try:
    resp = urllib.request.urlopen(req, timeout=120)
    d = json.loads(resp.read())
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode()[:500])
    sys.exit(1)

state["session"] = d.get("session", state["session"])
state["remaining"] = d.get("remaining", state["remaining"])
if d.get("receipts"):
    state["receipts"].update(d["receipts"])
state["log"].append(
    {
        "q": question,
        "reply": d.get("reply"),
        "receipts": d.get("receipts"),
        "remaining": state["remaining"],
    }
)
json.dump(state, open(state_path, "w"), indent=1)
print("Q:", question)
print("A:", d.get("reply"))
print("remaining:", state["remaining"], "| receipts:", json.dumps(state["receipts"]))
