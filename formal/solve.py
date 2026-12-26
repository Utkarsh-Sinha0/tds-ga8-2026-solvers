"""The Formaliser's Gauntlet - instance FG-4B7194D011 - z3 solver (reconciled brief)."""
import json
from z3 import *

INSTANCE = "FG-4B7194D011"
JOBS = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7', 'J8', 'J9', 'J10', 'J11', 'J12', 'J13', 'J14', 'J15', 'J16', 'J17', 'J18']
LINES = ['M1', 'M2', 'M3', 'M4', 'M5', 'M6']
COST = {'J1': {'M1': 8, 'M2': 10, 'M3': 3, 'M4': 8, 'M5': 9, 'M6': 11}, 'J2': {'M1': 10, 'M2': 13, 'M3': 7, 'M4': 12, 'M5': 3, 'M6': 13}, 'J3': {'M1': 11, 'M2': 7, 'M3': 10, 'M4': 12, 'M5': 8, 'M6': 3}, 'J4': {'M1': 10, 'M2': 3, 'M3': 11, 'M4': 9, 'M5': 12, 'M6': 12}, 'J5': {'M1': 13, 'M2': 7, 'M3': 2, 'M4': 8, 'M5': 12, 'M6': 7}, 'J6': {'M1': 8, 'M2': 9, 'M3': 13, 'M4': 12, 'M5': 2, 'M6': 9}, 'J7': {'M1': 1, 'M2': 10, 'M3': 13, 'M4': 9, 'M5': 11, 'M6': 8}, 'J8': {'M1': 2, 'M2': 9, 'M3': 10, 'M4': 12, 'M5': 12, 'M6': 11}, 'J9': {'M1': 12, 'M2': 11, 'M3': 9, 'M4': 1, 'M5': 8, 'M6': 12}, 'J10': {'M1': 12, 'M2': 9, 'M3': 8, 'M4': 1, 'M5': 11, 'M6': 9}, 'J11': {'M1': 11, 'M2': 10, 'M3': 2, 'M4': 11, 'M5': 11, 'M6': 13}, 'J12': {'M1': 9, 'M2': 1, 'M3': 8, 'M4': 7, 'M5': 13, 'M6': 8}, 'J13': {'M1': 2, 'M2': 8, 'M3': 13, 'M4': 1, 'M5': 12, 'M6': 7}, 'J14': {'M1': 11, 'M2': 11, 'M3': 10, 'M4': 10, 'M5': 8, 'M6': 1}, 'J15': {'M1': 7, 'M2': 11, 'M3': 10, 'M4': 1, 'M5': 13, 'M6': 10}, 'J16': {'M1': 9, 'M2': 3, 'M3': 11, 'M4': 11, 'M5': 7, 'M6': 11}, 'J17': {'M1': 12, 'M2': 10, 'M3': 9, 'M4': 1, 'M5': 10, 'M6': 9}, 'J18': {'M1': 10, 'M2': 13, 'M3': 8, 'M4': 12, 'M5': 13, 'M6': 1}}
ELIG = {'J1': ['M3', 'M4'], 'J2': ['M3', 'M4', 'M5', 'M6'], 'J3': ['M1', 'M3', 'M5', 'M6'], 'J4': ['M2', 'M3', 'M5'], 'J5': ['M2', 'M3', 'M6'], 'J6': ['M1', 'M2', 'M5', 'M6'], 'J7': ['M1', 'M6'], 'J8': ['M1', 'M4'], 'J9': ['M1', 'M4'], 'J10': ['M1', 'M3', 'M4'], 'J11': ['M3', 'M4', 'M6'], 'J12': ['M2', 'M3', 'M4', 'M5'], 'J13': ['M1', 'M4', 'M6'], 'J14': ['M5', 'M6'], 'J15': ['M3', 'M4', 'M5'], 'J16': ['M2', 'M6'], 'J17': ['M2', 'M4', 'M6'], 'J18': ['M2', 'M3', 'M5', 'M6']}   # J10->M4 allowed: Section G waives Section F
CONFLICTS = [['J14', 'J6'], ['J18', 'J8'], ['J17', 'J3'], ['J12', 'J6'], ['J4', 'J6']]
PRECEDENCE = [['J15', 'J2'], ['J8', 'J18'], ['J1', 'J6'], ['J12', 'J17']]
TARGET = 33

tier = {m: int(m[1:]) for m in LINES}
idx = {m: i for i, m in enumerate(LINES)}
x = {j: Int(f"x_{j}") for j in JOBS}
s = Optimize()
for j in JOBS:
    s.add(Or([x[j] == idx[m] for m in ELIG[j]]))
for i, m in enumerate(LINES):
    s.add(Sum([If(x[j] == i, 1, 0) for j in JOBS]) <= 4)
s.add(Sum([If(x[j] == idx["M1"], 1, 0) for j in JOBS]) == 3)
for a, b in CONFLICTS:
    s.add(x[a] != x[b])
for a, b in PRECEDENCE:
    s.add(Or([And(x[a] == idx[ma], x[b] == idx[mb]) for ma in LINES for mb in LINES if tier[ma] < tier[mb]]))
obj = Sum([If(x[j] == idx[m], COST[j][m], 0) for j in JOBS for m in LINES])
s.minimize(obj)
assert s.check() == sat
mdl = s.model()
assignment = {j: LINES[mdl[x[j]].as_long()] for j in JOBS}
total = sum(COST[j][assignment[j]] for j in JOBS)
print(json.dumps({"instance": INSTANCE, "assignment": assignment, "objective": total, "target": TARGET}, indent=1))
