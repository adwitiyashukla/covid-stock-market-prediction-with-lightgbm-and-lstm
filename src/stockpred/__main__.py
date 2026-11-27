import argparse
import time

from stockpred import charts, crash, data, events, fetch, rank, regimes, site, vol, warn
from stockpred.config import load, log

STEPS = {
    "build": data.build,
    "regimes": regimes.run,
    "events": events.run,
    "crash": crash.run,
    "vol": vol.run,
    "rank": rank.run,
    "warn": warn.run,
}


def holdout(cfg):
    vol.report(cfg, dev=False)
    rank.report(cfg, dev=False)
    warn.report(cfg, dev=False)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stockpred")
    parser.add_argument("--config", default="config.toml")
    sub = parser.add_subparsers(dest="command", required=True)
    get = sub.add_parser("fetch", help="download the raw data")
    get.add_argument("--only", default="", help="comma separated steps, for example prices,fred")
    get.add_argument("--force", action="store_true", help="download again even if files exist")
    for name in STEPS:
        sub.add_parser(name)
    sub.add_parser("holdout", help="score 2023 to 2025 once the design is frozen")
    sub.add_parser("site", help="export the website data")
    sub.add_parser("charts", help="draw the README charts")
    sub.add_parser("all", help="run every step after fetch")
    args = parser.parse_args(argv)
    cfg = load(args.config)
    start = time.time()
    if args.command == "fetch":
        fetch.run(cfg, args.only, args.force)
    elif args.command in STEPS:
        STEPS[args.command](cfg)
    elif args.command == "holdout":
        holdout(cfg)
    elif args.command == "site":
        site.run(cfg)
    elif args.command == "charts":
        charts.run(cfg)
    elif args.command == "all":
        for name, step in STEPS.items():
            log(f"== {name}")
            step(cfg)
        log("== holdout")
        holdout(cfg)
        log("== site")
        site.run(cfg)
        log("== charts")
        charts.run(cfg)
    log(f"finished in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
