from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from deepts.data.loader import load_electricity_dataset


def create_archive(path: Path, rows: list[str]) -> Path:
    header = (
        "@relation Electricity\n"
        "@attribute series_name string\n"
        "@attribute start_timestamp date\n"
        "@frequency hourly\n"
        "@missing false\n"
        "@equallength true\n"
        "@data\n"
    )

    content = header + "\n".join(rows)

    with ZipFile(path, "w") as archive:
        archive.writestr(
            "electricity_hourly_dataset.tsf",
            content,
        )

    return path


def test_load_valid_dataset(tmp_path):
    path = create_archive(
        tmp_path / "dataset.zip",
        [
            "T1:2012-01-01 00-00-01:10,20,30",
            "T2:2012-01-01 00-00-01:40,50,60",
        ],
    )

    result = load_electricity_dataset(path)

    expected = pd.DataFrame(
        {
            "T1": [10.0, 20.0, 30.0],
            "T2": [40.0, 50.0, 60.0],
        },
        index=pd.date_range(
            "2012-01-01 00:00:01",
            periods=3,
            freq="h",
            name="timestamp",
        ),
    )

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            [],
            "No time series found",
        ),
        (
            [
                "T1:2012-01-01 00-00-01:10,20",
                "T1:2012-01-01 00-00-01:30,40",
            ],
            "Duplicate series name",
        ),
        (
            [
                "T1:2012-01-01 00-00-01:10,20",
                "T2:2012-01-02 00-00-01:30,40",
            ],
            "Inconsistent start timestamp",
        ),
        (
            [
                "T1:2012-01-01 00-00-01:10,20",
                "T2:2012-01-01 00-00-01:30",
            ],
            "Inconsistent series length",
        ),
        (
            [
                "T1:2012-01-01 00-00-01:10,nan,30",
            ],
            "Invalid observations",
        ),
    ],
)
def test_load_invalid_dataset(tmp_path, rows, message):
    path = create_archive(
        tmp_path / "invalid_dataset.zip",
        rows,
    )

    with pytest.raises(ValueError, match=message):
        load_electricity_dataset(path)
