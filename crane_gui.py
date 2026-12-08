"""Operator GUI for the gantry-crane identification experiments.

    D:\Projects\RL\SAC\Scripts\python.exe crane_gui.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    from crane_ident.gui import main
    raise SystemExit(main())
