"""python -m defensive_block report --match <id> [--team <id>] [-o out.csv] [--clips] | demo"""
import sys

from .report import main

if __name__ == "__main__":
    sys.exit(main())
