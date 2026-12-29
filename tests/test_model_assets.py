import hashlib
import io

import pytest

from backend import model_assets


def test_missing_bioclip_download_verified_and_cached(monkeypatch, tmp_path):
    blob = b"test-model"
    monkeypatch.setattr(model_assets, "BIOCLIP_SHA256", hashlib.sha256(blob).hexdigest())
    monkeypatch.setattr(model_assets, "BIOCLIP_SIZE", len(blob))
    monkeypatch.setattr(model_assets.tempfile, "gettempdir", lambda: str(tmp_path / "cache"))
    calls = []
    def open_url(req, timeout):
        calls.append(req.full_url)
        return io.BytesIO(blob)
    monkeypatch.setattr(model_assets.urllib.request, "urlopen", open_url)
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    path = model_assets.resolve_bioclip(model_dir)
    assert path.read_bytes() == blob
    assert model_assets.resolve_bioclip(model_dir) == path
    assert calls == [model_assets.BIOCLIP_URL]


def test_reject_incomplete_and_corrupt_bioclip(monkeypatch, tmp_path):
    blob = b"test-model"
    monkeypatch.setattr(model_assets, "BIOCLIP_SHA256", hashlib.sha256(blob).hexdigest())
    monkeypatch.setattr(model_assets, "BIOCLIP_SIZE", len(blob))
    monkeypatch.setattr(model_assets.tempfile, "gettempdir", lambda: str(tmp_path / "cache"))
    monkeypatch.setattr(model_assets.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"bad"))
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    with pytest.raises(ValueError, match="checksum"):
        model_assets.resolve_bioclip(model_dir)
    assert not list((tmp_path / "cache").rglob("*.onnx"))
    assert not list((tmp_path / "cache").rglob("*.partial"))


def test_v10_remote_asset_checksum_and_cache(monkeypatch, tmp_path):
    blob = b"v10-asset"
    filename = "crop_v10_lower.onnx"
    monkeypatch.setitem(model_assets.V10_ASSETS, filename, (len(blob), hashlib.sha256(blob).hexdigest()))
    monkeypatch.setattr(model_assets.tempfile, "gettempdir", lambda: str(tmp_path / "cache"))
    calls = []
    def get(req, timeout):
        calls.append(req.full_url)
        return io.BytesIO(blob)
    monkeypatch.setattr(model_assets.urllib.request, "urlopen", get)
    d = tmp_path / "models";d.mkdir()
    p = model_assets.resolve_v10(d, filename)
    assert p.read_bytes() == blob
    assert model_assets.resolve_v10(d, filename) == p
    assert len(calls) == 1 and model_assets.V10_REV in calls[0]
    p.unlink()
    monkeypatch.setattr(model_assets.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="checksum"):
        model_assets.resolve_v10(d, filename)
    assert not p.exists()
    assert not list((tmp_path / "cache").rglob("*.partial"))
