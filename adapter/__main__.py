"""Command line: python -m adapter <config.yaml> [--cases 01 10]"""
from __future__ import annotations

import argparse
import sys

import yaml

from adapter.runner import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m adapter", description=__doc__)
    parser.add_argument("config", help="YAML file: out, source, steps, target")
    parser.add_argument("--cases", nargs="+", help="only these cases (default: all the source finds)")
    args = parser.parse_args(argv)

    with open(args.config) as f:
        config = yaml.safe_load(f)
    summaries = run(config, cases=args.cases)

    for s in summaries:
        print(f"{s['case']} {s['name']}: {s['status'].upper()}" + (f" -> {s['output']}" if s["output"] else ""))
        for entry in s["log"]:
            if entry.get("type") == "validate":
                label = f" [{entry['label']}]" if entry["label"] else ""
                print(f"    validate{label}: " + ("all checks passed" if entry["passed"] else "; ".join(entry["problems"])))
        if s["error"]:
            print(f"    stopped: {s['error']}")
    failed = sum(s["status"] != "ok" for s in summaries)
    print(f"{len(summaries) - failed} of {len(summaries)} ok; reports in {config['out']}/reports/")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
