from pathlib import Path

ROOT       = Path(__file__).resolve().parent.parent.parent
DATASETS   = ROOT / "datasets"
OUTPUTS    = ROOT / "outputs"
CACHE      = ROOT / "cache"
LOGS       = OUTPUTS / "logs"
RUNS       = OUTPUTS / "runs"
METRICS    = RUNS / "metrics"
HITS       = RUNS / "hits"
PLOTS      = OUTPUTS / "plots"


# ---------------------

TRANSFORMED_DATASETS = DATASETS / "transformed"


