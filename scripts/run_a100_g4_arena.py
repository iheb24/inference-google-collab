#!/usr/bin/env python3
"""Run the A100 & G4 vLLM Arena benchmark suite (alias for a100_arena.bench_runner:main)."""

from a100_arena.bench_runner import main

if __name__ == "__main__":
    raise SystemExit(main())
