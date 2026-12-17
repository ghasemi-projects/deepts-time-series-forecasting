from pathlib import Path
from zipfile import ZipFile

import numpy as np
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


def test_loader_ignores_empty_lines_and_comments(
    tmp_path: Path,
) -> None:
    content = (
        "# Dataset comment\n"
        "\n"
        "@attribute series_name string\n"
        "@attribute start_timestamp date\n"
        "@frequency hourly\n"
        "@data\n"
        "\n"
        "# First series\n"
        "T1:2012-01-01 00-00-01:1,2,3\n"
        "\n"
        "# Second series\n"
        "T2:2012-01-01 00-00-01:4,5,6\n"
        "\n"
    )

    archive_path = tmp_path / "electricity.zip"

    with ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "electricity_hourly_dataset.tsf",
            content,
        )

    result = load_electricity_dataset(archive_path)

    assert result.shape == (3, 2)
    assert list(result.columns) == ["T1", "T2"]

    np.testing.assert_array_equal(
        result["T1"].to_numpy(),
        [1.0, 2.0, 3.0],
    )

    np.testing.assert_array_equal(
        result["T2"].to_numpy(),
        [4.0, 5.0, 6.0],
    )
