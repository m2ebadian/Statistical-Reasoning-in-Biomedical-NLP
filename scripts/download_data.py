import hashlib
import io
import csv
import tarfile

from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

PUBMEDQA_URL = (
    "https://raw.githubusercontent.com/"
    "pubmedqa/pubmedqa/master/data/ori_pqal.json"
)

PUBMEDQA_HASH = (
    "8b3276be8942ebbd77f3ddcda12c1749bf0"
    "e490045a736fd8438ee40cf37a41d"
)

SCIFACT_URL = (
    "https://scifact.s3-us-west-2.amazonaws.com/"
    "release/latest/data.tar.gz"
)


def download(url):

    with urlopen(url, timeout=120) as response:
        return response.read()


def verify(content, expected_hash):

    actual_hash = hashlib.sha256(content).hexdigest()

    if actual_hash != expected_hash:
        raise ValueError(
            f"Checksum mismatch: {actual_hash}"
        )


def prepare_pubmedqa():

    path = RAW / "ori_pqal.json"

    if path.exists():

        verify(path.read_bytes(), PUBMEDQA_HASH)

    else:

        content = download(PUBMEDQA_URL)

        verify(content, PUBMEDQA_HASH)

        path.write_bytes(content)

    print("PubMedQA verified.")


def prepare_scifact():

    directory = RAW / "scifact"

    directory.mkdir(parents=True, exist_ok=True)

    with open(directory / "source_manifest.csv") as file:
        manifest = list(csv.DictReader(file))

    missing = [
        row for row in manifest
        if not (directory / row["filename"]).exists()
    ]

    if missing:

        archive = download(SCIFACT_URL)

        with tarfile.open(
            fileobj=io.BytesIO(archive),
            mode="r:gz"
        ) as tar:

            for row in missing:

                filename = row["filename"]

                members = [
                    member for member in tar.getmembers()
                    if member.isfile()
                    and Path(member.name).name == filename
                ]

                if len(members) != 1:
                    raise ValueError(filename)

                with tar.extractfile(members[0]) as file:
                    content = file.read()

                verify(content, row["sha256"])

                (directory / filename).write_bytes(content)

    for row in manifest:

        path = directory / row["filename"]

        verify(path.read_bytes(), row["sha256"])

        print(f"SciFact: {path.name} verified.")


if __name__ == "__main__":

    RAW.mkdir(parents=True, exist_ok=True)

    prepare_pubmedqa()
    prepare_scifact()

    print("All datasets verified.")
