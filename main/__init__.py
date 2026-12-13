from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH   = PROJECT_ROOT / "data" / "AnalysisResults.root"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGS_DIR = RESULTS_DIR / "figures"
