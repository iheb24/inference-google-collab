#!/usr/bin/env python3
"""Run the full offline CPU validation suite (zero GPU / zero CCU required)."""

from a100_arena.cpu_validator import main

if __name__ == "__main__":
    raise SystemExit(main())
