% The Formaliser's Gauntlet - reconciled night-shift assignment model
% Instance token: FG-4B7194D011
% Solver: MiniZinc (Gecode) - solve minimize total_cost;
% Jobs: J1 J2 J3 J4 J5 J6 J7 J8 J9 J10 J11 J12 J13 J14 J15 J16 J17 J18
% Lines: M1 M2 M3 M4 M5 M6 (priority tier 1..6, lower tier number = higher priority)
% Reconciled rules: Brief Section A (capacity <= 4), Section B clearances,
% Section C separations, Section D tier precedence, Section E2 (M1 exactly 3),
% Section G waives Section F (J10 stays cleared for M4). Section E ignored.

% Job identifiers (J1..J18) and line identifiers (M1..M6) for instance FG-4B7194D011
array[1..18] of string: JOB_IDS = ["J1","J2","J3","J4","J5","J6","J7","J8","J9","J10","J11","J12","J13","J14","J15","J16","J17","J18"];
array[1..6] of string: LINE_IDS = ["M1","M2","M3","M4","M5","M6"];

int: N_JOBS = 18;
int: N_LINES = 6;
set of int: JOBS = 1..N_JOBS;   % J1..J18
set of int: LINES = 1..N_LINES; % M1..M6

% cost[j][l]: running cost of job j on line l
array[JOBS, LINES] of int: cost = [|
  [8, 10, 3, 8, 9, 11],
  [10, 13, 7, 12, 3, 13],
  [11, 7, 10, 12, 8, 3],
  [10, 3, 11, 9, 12, 12],
  [13, 7, 2, 8, 12, 7],
  [8, 9, 13, 12, 2, 9],
  [1, 10, 13, 9, 11, 8],
  [2, 9, 10, 12, 12, 11],
  [12, 11, 9, 1, 8, 12],
  [12, 9, 8, 1, 11, 9],
  [11, 10, 2, 11, 11, 13],
  [9, 1, 8, 7, 13, 8],
  [2, 8, 13, 1, 12, 7],
  [11, 11, 10, 10, 8, 1],
  [7, 11, 10, 1, 13, 10],
  [9, 3, 11, 11, 7, 11],
  [12, 10, 9, 1, 10, 9],
  [10, 13, 8, 12, 13, 1]
|];

% eligible[j][l]: 1 if job j is cleared for line l (J10 includes M4 per Sections B and G)
array[JOBS, LINES] of int: eligible = [|
  [0, 0, 1, 1, 0, 0],
  [0, 0, 1, 1, 1, 1],
  [1, 0, 1, 0, 1, 1],
  [0, 1, 1, 0, 1, 0],
  [0, 1, 1, 0, 0, 1],
  [1, 1, 0, 0, 1, 1],
  [1, 0, 0, 0, 0, 1],
  [1, 0, 0, 1, 0, 0],
  [1, 0, 0, 1, 0, 0],
  [1, 0, 1, 1, 0, 0],
  [0, 0, 1, 1, 0, 1],
  [0, 1, 1, 1, 1, 0],
  [1, 0, 0, 1, 0, 1],
  [0, 0, 0, 0, 1, 1],
  [0, 0, 1, 1, 1, 0],
  [0, 1, 0, 0, 0, 1],
  [0, 1, 0, 1, 0, 1],
  [0, 1, 1, 0, 1, 1]
|];

% Section C: separations - pairs (job a, job b) that must not share a line
array[1..5, 2] of int: forbidden_pairs = [| (J14,J6), (J18,J8), (J17,J3), (J12,J6), (J4,J6) |];
% Section D: tier precedence - pairs (a, b): line(a) must be strictly higher priority (lower tier number) than line(b)
array[1..4, 2] of int: precedence_pairs = [| (J15,J2), (J8,J18), (J1,J6), (J12,J17) |];

var LINES: assign[JOBS];
var int: total_cost;

% Section A: capacity at most 4 jobs per line
constraint forall(l in LINES)(sum(j in JOBS)(bool2int(assign[j] = l)) <= 4);

% Section E2: M1 must run exactly 3 jobs
constraint sum(j in JOBS)(bool2int(assign[j] = 1)) = 3;

% Section B: clearances
constraint forall(j in JOBS)(eligible[j, assign[j]] = 1);

% Section C: separations
constraint forall(p in 1..5)(assign[forbidden_pairs[p,1]] != assign[forbidden_pairs[p,2]]);

% Section D: tier precedence (lower line index = higher priority tier)
constraint forall(p in 1..4)(assign[precedence_pairs[p,1]] < assign[precedence_pairs[p,2]]);

constraint total_cost = sum(j in JOBS)(cost[j, assign[j]]);

solve minimize total_cost;

output ["total_cost=", show(total_cost), " assignment=", show(assign), "\n"];

