"""Load the Monash Electricity Hourly dataset."""

from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

DATASET_MEMBER = "electricity_hourly_dataset.tsf"
TIMESTAMP_FORMAT = "%Y-%m-%d %H-%M-%S"


def load_electricity_dataset(path: str | Path) -> pd.DataFrame:
    """Load hourly electricity series into an aligned DataFrame."""
    path = Path(path)

    series: dict[str, np.ndarray] = {}
    start_timestamp = None
    series_length = None
    data_started = False

    with ZipFile(path) as archive:
        with archive.open(DATASET_MEMBER) as file:
            for raw_line in file:
                line = raw_line.decode("cp1252").strip()

                if not line or line.startswith("#"):
                    continue

                if line == "@data":
                    data_started = True
                    continue

                if not data_started:
                    continue

                name, timestamp, values = line.split(":", maxsplit=2)

                if name in series:
                    raise ValueError(f"Duplicate series name: {name}")

                start = datetime.strptime(timestamp, TIMESTAMP_FORMAT)

                observations = np.asarray(
                    values.split(","),
                    dtype=np.float64,
                )

                if not np.isfinite(observations).all():
                    raise ValueError(f"Invalid observations in series: {name}")

                if start_timestamp is None:
                    start_timestamp = start
                    series_length = len(observations)

                if start != start_timestamp:
                    raise ValueError(f"Inconsistent start timestamp: {name}")

                if len(observations) != series_length:
                    raise ValueError(f"Inconsistent series length: {name}")

                series[name] = observations

    if not series:
        raise ValueError("No time series found in the dataset.")

    index = pd.date_range(
        start=start_timestamp,
        periods=series_length,
        freq="h",
        name="timestamp",
    )

    return pd.DataFrame(series, index=index)
