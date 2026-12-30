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
from boatrace_predictor.paper import OMURA, ledger, program, registry, service, venue_root


def today():
    return (utc_now() + service.JST).date()


def main():
    parser = argparse.ArgumentParser(description="Local forecasts for one stadium")
    parser.add_argument(
        "action",
        choices=[
            "init",
            "once",
            "serve",
            "status",
            "export",
            "predictions",
            "refresh",
            "settle",
            "health",
        ],
    )
    parser.add_argument("--stadium", type=int, choices=range(1, 25), default=OMURA)
    parser.add_argument("--include-program", action="store_true", help="Also predict from programs")
    parser.add_argument("--root", type=Path, default=Path("artifacts/paper"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    stadium = args.stadium
    root = venue_root(args.root, stadium)
    if args.include_program:
        if stadium == OMURA:
            parser.error("--include-program requires a separate stadium")
        program.load(root, stadium)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pulse = root / "heartbeat.json"
    if args.action == "health":
        if not pulse.exists() or time.time() - pulse.stat().st_mtime > 180:
            raise SystemExit(1)
        state = json.loads(pulse.read_text())
        print(json.dumps(state))
        if not state["quarter_ready"] or state.get("stadium_number", OMURA) != stadium:
            raise SystemExit(1)
        return
    if args.action == "init":
        if stadium == OMURA:
            registry.bootstrap(root, args.artifacts, today())
        elif not registry.path(root, registry.FIXED).exists():
            parser.error("先に場別ノートでモデルの選定と登録を完了してください")
        registry.load(root, registry.FIXED, stadium)
    with closing(ledger.connect(root, stadium)) as db:
        if args.action in ("init", "status"):
            print(
                json.dumps(
                    dict(
                        stadium_number=stadium,
                        program=json.loads((root / "program/manifest.json").read_text())
                        if (root / "program/manifest.json").is_file()
                        else None,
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
        if args.action == "predictions":
            writer = csv.writer(sys.stdout)
            writer.writerow(
                [
                    "stadium_number",
                    "day",
                    "number",
                    "family",
                    "version",
                    "cutoff",
                    "ticket",
                    "probability",
                ]
            )
            for row in db.execute("SELECT * FROM forecasts ORDER BY day,number,family"):
                models = json.loads(row["probabilities"])
                for ticket, p in ledger.mean_probabilities(models, row["family"]):
                    writer.writerow(
                        [
                            stadium,
                            row["day"],
                            row["number"],
                            row["family"],
                            row["version"],
                            row["cutoff"],
                            ticket,
                            p,
                        ]
                    )
            return
        engine = open_readonly_engine(Settings())
        try:
            if args.action == "settle":
                print(ledger.settle(db, engine, utc_now()))
                return
            if args.action == "refresh":
                print(registry.refresh(root, engine, today(), stadium))
                return
            registry.load(root, registry.FIXED, stadium)
            retry = 0
            while True:
                try:
                    current = registry.quarter(today())
                    if time.monotonic() >= retry:
                        try:
                            if not registry.path(root, current).exists():
                                registry.refresh(root, engine, today(), stadium)
                            registry.load(root, current, stadium)
                            ready = True
                        except Exception:
                            logging.exception("quarterly refresh unavailable")
                            ready = False
                            retry = time.monotonic() + 3600
                    info = service.cycle(db, engine, root, include_program=args.include_program)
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
