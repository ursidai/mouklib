#!/usr/bin/env python3
"""Run benchmark programs in turn and print the best time of each measurement, in nanoseconds.

usage: compare.py ROUNDS NAME=PROGRAM...
"""
import subprocess
import sys

rounds, programs = int(sys.argv[1]), [a.split("=", 1) for a in sys.argv[2:]]
best = {}
for _ in range(rounds):
    for name, program in programs:
        for line in subprocess.run([program], capture_output=True, text=True, check=True).stdout.splitlines():
            what, ns = line.split("\t")
            row = best.setdefault(what, {})
            row[name] = min(float(ns), row.get(name, float("inf")))
print("| Work | " + " | ".join(n for n, _ in programs) + " |")
print("|---|" + "---:|" * len(programs))
for what, row in best.items():
    print(f"| `{what}` | " + " | ".join(f"{row[n]:.2f}" if n in row else "" for n, _ in programs) + " |")
