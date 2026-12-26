"""python -m boatrace_predictor.paper --help"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from contextlib import closing
from pathlib import Path

from boatrace_predictor.config import Settings
from boatrace_predictor.database import open_readonly_engine
from boatrace_predictor.inference.clock import utc_now
from boatrace_predictor.paper import ledger, registry, service


def today():
    return (utc_now() + service.JST).date()


def main():
    parser = argparse.ArgumentParser(description="Omura paper trading only")
    parser.add_argument(
        "action",
        choices=["init", "once", "serve", "status", "export", "refresh", "settle", "health"],
    )
    parser.add_argument("--root", type=Path, default=Path("artifacts/paper"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    root = args.root
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pulse = root / "heartbeat.json"
    if args.action == "health":
        if not pulse.exists() or time.time() - pulse.stat().st_mtime > 180:
            raise SystemExit(1)
        state = json.loads(pulse.read_text())
        print(json.dumps(state))
        if not state["quarter_ready"]:
            raise SystemExit(1)
        return
    if args.action == "init":
        registry.bootstrap(root, args.artifacts, today())
    with closing(ledger.connect(root)) as db:
        if args.action in ("init", "status"):
            print(
                json.dumps(
                    dict(
                        heartbeat=json.loads(pulse.read_text()) if pulse.exists() else None,
                        bundles=[
                            json.loads(f.read_text())
                            for f in sorted(root.glob("models/*/manifest.json"))
                        ],
                        forecasts=db.execute("SELECT count(*) FROM forecasts").fetchone()[0],
                        issues=[
                            dict(r)
                            for r in db.execute("SELECT * FROM issues ORDER BY day DESC LIMIT 24")
                        ],
                        portfolios=ledger.summary(db),
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.action == "export":
            rows = db.execute("SELECT * FROM history ORDER BY day,number,strategy")
            writer = csv.writer(sys.stdout)
            writer.writerow([col[0] for col in rows.description])
            writer.writerows(rows)
            return
        engine = open_readonly_engine(Settings())
        try:
            if args.action == "settle":
                print(ledger.settle(db, engine, utc_now()))
                return
            if args.action == "refresh":
                print(registry.refresh(root, engine, today()))
                return
            registry.load(root, registry.FIXED)
            retry = 0
            while True:
                try:
                    current = registry.quarter(today())
                    if time.monotonic() >= retry:
                        try:
                            if not registry.path(root, current).exists():
                                registry.refresh(root, engine, today())
                            registry.load(root, current)
                            ready = True
                        except Exception:
                            logging.exception("quarterly refresh unavailable")
                            ready = False
                            retry = time.monotonic() + 3600
                    info = service.cycle(db, engine, root)
                    info["utc"] = utc_now().isoformat()
                    info["quarter_ready"] = ready
                    if args.action == "once":
                        print(json.dumps(info))
                        return
                    tmp = root / f".beat-{os.getpid()}"
                    tmp.write_text(json.dumps(info))
                    tmp.replace(pulse)
                except Exception:
                    if args.action == "once":
                        raise
                    logging.exception("cycle failed")
                time.sleep(30)
        finally:
            engine.dispose()


if __name__ == "__main__":
    main()
