"""Show progress of an AACBO v0.12 run using completed checkpoint files."""
import argparse
from datetime import datetime
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
ROUTES = (97, 98, 100, 101, 106, 109, 110, 112)
SEEDS = range(3100, 3124)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/validation_v012/routes")
    parser.add_argument("--log", type=Path, default=ROOT / "logs/v012-all.log")
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--once", action="store_true", help="Print a single status snapshot")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")

    start_time, start_count = time.monotonic(), None
    total = len(ROUTES) * len(SEEDS)
    try:
        while True:
            counts = {route: sum((args.output / str(route) / f"{seed}.json").is_file()
                                 for seed in SEEDS) for route in ROUTES}
            count = sum(counts.values())
            if start_count is None:
                start_count = count
            log_line, exit_code = "", None
            if args.log.is_file():
                lines = args.log.read_text(encoding="utf-8", errors="replace").splitlines()
                if lines:
                    log_line = lines[-1]
                    match = re.fullmatch(r"\S+ exited (\d+)", log_line)
                    if match:
                        exit_code = int(match[1])
            complete = count == total and (args.output / "summary.json").is_file()
            elapsed = time.monotonic() - start_time
            remaining = (round(elapsed * (total - count) / (count - start_count))
                         if count > start_count and count < total else None)
            status = ("complete" if complete else "failed" if exit_code
                      else f"ETA ~{remaining}s" if remaining is not None else "waiting for results")
            print(f"{datetime.now():%H:%M:%S} | {count}/{total} blocks, "
                  f"{count * 5}/{total * 5} trajectories | {status}")
            print("  " + "  ".join(f"{route}km {n}/{len(SEEDS)}" for route, n in counts.items()))
            if log_line:
                print(f"  {log_line}")
            if args.once or complete or exit_code:
                return 1 if exit_code else 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
