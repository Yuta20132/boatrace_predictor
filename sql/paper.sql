-- Install after crawler migration 010. Only the paper publisher writes these tables.
CREATE TABLE IF NOT EXISTS paper_decisions (
  prediction_id VARCHAR(64) COLLATE utf8mb4_bin PRIMARY KEY,
  family VARCHAR(16) NOT NULL,
  saved_at_utc DATETIME(6) NOT NULL,
  model_probabilities JSON NOT NULL,
  decision JSON NOT NULL,
  stakes_yen JSON NOT NULL,
  payload_hash BINARY(32) NOT NULL,
  FOREIGN KEY (prediction_id) REFERENCES prediction_sets(prediction_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS paper_settlements (
  prediction_id VARCHAR(64) COLLATE utf8mb4_bin PRIMARY KEY,
  fetch_id BIGINT UNSIGNED NOT NULL,
  settled_at_utc DATETIME(6) NOT NULL,
  outcome VARCHAR(16) NOT NULL,
  returned_per_bet_yen INT UNSIGNED NOT NULL,
  FOREIGN KEY (prediction_id) REFERENCES paper_decisions(prediction_id),
  FOREIGN KEY (fetch_id) REFERENCES source_fetches(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
