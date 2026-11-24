"""Delegates to kagglekit: python scripts/verify_manifests.py"""
import sys

from kagglekit.cli import main

sys.exit(main(["verify"]))
