import hashlib

import pytest

from tweet_sentiment import assets


def test_fetch_verifies_fresh_and_cached_inputs(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_bytes(b"verified benchmark input")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(assets, "GLOVE_ASSET", ("input.txt", source.as_uri(), expected))
    output = tmp_path / "downloads"

    assets.fetch_data(output)
    downloaded = output / "input.txt"
    assert downloaded.read_bytes() == source.read_bytes()
    source.unlink()
    assets.fetch_data(output)

    downloaded.write_bytes(b"incomplete download")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        assets.fetch_data(output)


def test_fetch_never_publishes_a_download_with_an_unexpected_digest(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_bytes(b"unexpected content")
    monkeypatch.setattr(assets, "GLOVE_ASSET", ("input.txt", source.as_uri(), "0" * 64))
    output = tmp_path / "downloads"
    with pytest.raises(ValueError, match="unexpected SHA-256"):
        assets.fetch_data(output)
    assert not list(output.iterdir())
