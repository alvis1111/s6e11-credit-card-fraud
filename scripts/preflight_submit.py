"""Delegates to kagglekit: python scripts/preflight_submit.py file.csv [...]"""
import sys

from kagglekit.cli import main

sys.exit(main(["preflight", *sys.argv[1:]]))
