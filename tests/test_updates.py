import io
import json

from qrmremover import updates
from qrmremover.updates import fetch_latest_release, is_newer, parse_version


def test_parse_version():
    assert parse_version("v1.0.19") == (1, 0, 19)
    assert parse_version("0.4") == (0, 4)
    assert parse_version("nightly") is None


def test_is_newer():
    assert is_newer("v0.4.0", "0.3.1")
    assert is_newer("v0.10.0", "0.9.9")  # numeric, not alphabetical
    assert not is_newer("v0.3.1", "0.3.1")
    assert not is_newer("v0.3.0", "0.3.1")
    assert not is_newer("garbage", "0.3.1")


def test_fetch_latest_release_reads_tag_and_url(monkeypatch):
    payload = {"tag_name": "v0.4.0", "html_url": "https://example.invalid/r"}
    monkeypatch.setattr(updates.urllib.request, "urlopen",
                        lambda *a, **k: io.StringIO(json.dumps(payload)))
    assert fetch_latest_release() == ("v0.4.0", "https://example.invalid/r")


def test_fetch_latest_release_swallows_failures(monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(updates.urllib.request, "urlopen", offline)
    assert fetch_latest_release() is None
