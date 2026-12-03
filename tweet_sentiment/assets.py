"""Fetch and verify the project's Twitter GloVe embeddings."""

import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from .data import file_sha256

GLOVE_ASSET = (
    "glove.twitter.27B.50d.txt.gz",
    "https://zenodo.org/records/3237458/files/glove.twitter.27B.50d.txt.gz",
    "1317b943f0007edc17f275f57840cd60ca7a7d1395508d4b3b1e4461fc4ec0fa",
)


def fetch_data(output: Path) -> None:
    filename, url, expected = GLOVE_ASSET
    output.mkdir(parents=True, exist_ok=True)
    destination = output / filename
    if destination.exists():
        if file_sha256(destination) != expected:
            raise ValueError(f"Checksum mismatch for {destination}. Move it aside and retry.")
    else:
        print(f"Downloading {filename}", flush=True)
        with NamedTemporaryFile(prefix=".download-", suffix=".partial", dir=output, delete=False) as sink:
            temporary = Path(sink.name)
        try:
            request = Request(url, headers={"User-Agent": "tweet-sentiment-analysis"})
            with urlopen(request, timeout=90) as source, temporary.open("wb") as sink:
                shutil.copyfileobj(source, sink, length=1024 * 1024)
            if file_sha256(temporary) != expected:
                raise ValueError(f"Downloaded {filename} has an unexpected SHA-256")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Verified {destination}", flush=True)
