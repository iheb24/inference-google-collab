#!/usr/bin/env python3
"""Thin wrapper delegating to a100_arena.gpu_guard:main."""
import sys
from a100_arena.gpu_guard import main

if __name__ == "__main__":
    raise SystemExit(main())
