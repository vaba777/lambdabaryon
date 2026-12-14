from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_PATH = PROJECT_ROOT / "main" / "data" / "raw" / "AnalysisResults.root"
FIGS_DIR = PROJECT_ROOT / "results" /"figures" / "dims_reduction"

print("Project Root:", PROJECT_ROOT, 
"\nData Input Dir:",DATA_PATH, 
"\nFigure Output Dir:",FIGS_DIR)