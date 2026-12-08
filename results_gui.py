"""Results viewer: interactive plots of the identified models.

  python results_gui.py                                        # browse data/runs and results/ (newest first)
  python results_gui.py data/runs/<session>/results/lab       # open one result folder
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crane_ident.results_viewer import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
