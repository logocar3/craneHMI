r"""igor_ident main window: data, identification (phi or x + phi), results, documents and tools in one place.

    D:\Projects\RL\SAC\Scripts\python.exe igor_gui.py [--tab Identify]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    from crane_ident.hub import main
    raise SystemExit(main())
