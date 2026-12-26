CREATE TABLE IF NOT EXISTS visits (
  visited_at INTEGER NOT NULL,
  ip TEXT NOT NULL,
  path TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS visits_time ON visits(visited_at);
