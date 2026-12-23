WITH versions AS (
 SELECT r.id AS race_id, r.race_date, r.race_number, rr.fetch_id, f.available_at_utc,
 ROW_NUMBER() OVER(PARTITION BY r.id ORDER BY f.available_at_utc DESC, rr.fetch_id DESC) AS rn
 FROM races r JOIN race_results rr ON rr.race_id=r.id JOIN source_fetches f ON f.id=rr.fetch_id
 WHERE r.stadium_number=24 AND r.race_date BETWEEN '2022-01-01' AND '2026-11-30' AND f.available_at_utc IS NOT NULL
)
SELECT v.race_id, v.race_date, v.race_number, er.entry_number, er.racer_number, er.place_code, er.actual_st, v.fetch_id, v.available_at_utc
FROM versions v JOIN entry_results er ON v.race_id=er.race_id AND v.fetch_id=er.fetch_id WHERE v.rn=1;
