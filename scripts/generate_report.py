#!/usr/bin/env python3
"""Thin wrapper delegating to a100_arena.report:main."""

from a100_arena.report import main

if __name__ == "__main__":
    raise SystemExit(main())
