import os
from pathlib import Path

RUN = Path(
    os.environ.get("RANK_RUN", Path(__file__).resolve().parent / "runs")
).resolve()
