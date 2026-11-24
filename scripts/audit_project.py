"""Delegates to kagglekit: python scripts/audit_project.py"""
import sys

from kagglekit.cli import main

sys.exit(main(["audit"]))
