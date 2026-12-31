#!/usr/bin/env python3
"""Thin wrapper delegating to a100_arena.chat_client:main."""

from a100_arena.chat_client import main

if __name__ == "__main__":
    raise SystemExit(main())
