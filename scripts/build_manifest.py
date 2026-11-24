"""Delegates to kagglekit: python scripts/build_manifest.py [tag ...]"""
import sys

from kagglekit.cli import main

sys.exit(main(["manifest", *sys.argv[1:]]))
