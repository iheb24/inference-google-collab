#!/usr/bin/env python3
"""Thin wrapper delegating to a100_arena.bench_runner:main."""

from a100_arena.bench_runner import main

if __name__ == "__main__":
    raise SystemExit(main())
