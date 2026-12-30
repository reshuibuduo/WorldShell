"""Allow running `python -m worldshell ...` directly."""
from worldshell.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
