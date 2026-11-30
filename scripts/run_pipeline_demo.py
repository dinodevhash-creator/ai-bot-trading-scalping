#!/usr/bin/env python3
"""End-to-end demo: generate multi-asset data, train Hybrid ML on XAUUSD, and compare Exness vs Headway."""

from __future__ import annotations

import subprocess
import sys


def run_step(args: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(args)}", flush=True)
    subprocess.run(args, check=True)


def main() -> None:
    cli = str(sys.executable.replace("/python", "/scalping-ai"))
    run_step([cli, "doctor"])
    run_step([cli, "init-sample-data", "--timeframe", "M5", "--bars", "4500"])
    run_step([cli, "train", "--symbol", "XAUUSD", "--timeframe", "M5", "--broker-profile", "exness_raw"])
    run_step([cli, "compare-brokers", "--symbol", "XAUUSD", "--timeframe", "M5", "--model-broker-profile", "exness_raw"])


if __name__ == "__main__":
    main()
