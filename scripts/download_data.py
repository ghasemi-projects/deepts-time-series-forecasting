"""Download the Electricity Hourly dataset from Zenodo."""

import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

DATASET_URL = (
    "https://zenodo.org/records/4656140/files/"
    "electricity_hourly_dataset.zip?download=1"
)

EXPECTED_MD5 = "18096614662b02640d265ad2a6a416bd"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "electricity_hourly_dataset.zip"


def verify_checksum(path: Path) -> bool:
    """Verify the downloaded dataset against the published checksum."""
    with path.open("rb") as file:
        checksum = hashlib.file_digest(
            file,
            lambda: hashlib.md5(usedforsecurity=False),
        )

    return checksum.hexdigest() == EXPECTED_MD5


def download_dataset() -> Path:
    """Download and validate the dataset archive."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists() and verify_checksum(OUTPUT_PATH):
        print("Dataset already exists and is valid.")
        return OUTPUT_PATH

    temporary_path = OUTPUT_PATH.with_suffix(".zip.part")

    print("Downloading Electricity Hourly dataset...")

    try:
        with (
            urlopen(DATASET_URL, timeout=60) as response,
            temporary_path.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)

        if not verify_checksum(temporary_path):
            raise ValueError("Dataset checksum verification failed.")

        temporary_path.replace(OUTPUT_PATH)

    finally:
        temporary_path.unlink(missing_ok=True)

    print("Download completed successfully.")
    return OUTPUT_PATH


if __name__ == "__main__":
    dataset_path = download_dataset()
    print(f"Dataset path: {dataset_path}")
