CREATE TABLE IF NOT EXISTS ledger_keys (
  run_id TEXT NOT NULL,
  key TEXT NOT NULL,
  account TEXT NOT NULL,
  delta INTEGER NOT NULL,
  PRIMARY KEY (run_id, key)
);
CREATE TABLE IF NOT EXISTS ledger_balances (
  run_id TEXT NOT NULL,
  account TEXT NOT NULL,
  balance INTEGER NOT NULL,
  PRIMARY KEY (run_id, account)
);
CREATE TABLE IF NOT EXISTS merkle_entries (
  run_id TEXT NOT NULL,
  idx INTEGER NOT NULL,
  data TEXT NOT NULL,
  PRIMARY KEY (run_id, idx)
);
