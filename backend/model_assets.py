"""Resolve the exact BioCLIP encoder when a hosting bundle excludes the large file.

A normal checkout uses its local model. Only the missing encoder is fetched, from
a public immutable repository revision, without uploading user photos or secrets.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import time
import urllib.request

BIOCLIP_FILENAME = "crop_bioclip_vision.onnx"
BIOCLIP_SIZE = 87384964
BIOCLIP_SHA256 = "ae858e6a807b3a19d1e1f9ecbe3cc5302badf0a6a0cddcc5d1728cdf9d28517a"
BIOCLIP_URL = (
    "https://raw.githubusercontent.com/Tadashikid/cropcurve/"
    "4481beeb8a3fc928b3b760bdfea6508d93276f3d/models/" + BIOCLIP_FILENAME
)


def _valid(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size != BIOCLIP_SIZE:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == BIOCLIP_SHA256


def resolve_bioclip(model_dir: Path) -> Path:
    local = model_dir / BIOCLIP_FILENAME
    if local.is_file():
        # The supplied source model is the same content used by the validated head.
        if not _valid(local):
            raise ValueError("Bundled BioCLIP encoder failed its checksum")
        return local

    cache = Path(tempfile.gettempdir()) / ("cropcurve-" + BIOCLIP_SHA256[:16])
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / BIOCLIP_FILENAME
    if _valid(target):
        return target

    # Each download writes its own unique temporary file, then atomically installs
    # only the fully verified asset. Concurrent cold starts cannot see partial bytes.
    fd, path = tempfile.mkstemp(prefix="bioclip-", suffix=".partial", dir=cache)
    partial = Path(path)
    try:
        count = 0
        digest = hashlib.sha256()
        deadline = time.monotonic() + 45
        with os.fdopen(fd, "wb") as output:
            req = urllib.request.Request(BIOCLIP_URL, headers={"User-Agent": "CropCurve-v5"})
            with urllib.request.urlopen(req, timeout=15) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    count += len(chunk)
                    if count > BIOCLIP_SIZE or time.monotonic() > deadline:
                        raise ValueError("BioCLIP asset exceeded the expected size or download time")
                    digest.update(chunk)
                    output.write(chunk)
        if count != BIOCLIP_SIZE or digest.hexdigest() != BIOCLIP_SHA256:
            raise ValueError("Downloaded BioCLIP encoder failed its checksum")
        os.replace(partial, target)
        return target
    finally:
        partial.unlink(missing_ok=True)

# The assets-only parent commit is immutable. No photos or secrets are uploaded.
V10_REV = "6fc54f4eed37f8808aa5bb48d2743fcd889c55be"
V10_ASSETS = {
    "crop_v10_lower.onnx": (21369312, "b6ac492317350471f4010ea2286512b35d51788cd5fcbf059f885f085a454fac"),
    "crop_v10_upper.onnx": (14429049, "9f3f21c66bec9230f85f4eac059db92b4aa887a83cac9e2bc2e0418a67ea619a"),
}


def resolve_v10(model_dir: Path, filename: str) -> Path:
    size, sha = V10_ASSETS[filename]

    def valid(path):
        if not path.is_file() or path.stat().st_size != size:
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == sha

    local = model_dir / filename
    if local.is_file():
        if not valid(local):
            raise ValueError("Bundled V10 asset checksum mismatch")
        return local
    cache = Path(tempfile.gettempdir()) / ("cropcurve-v10-" + sha[:16])
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / filename
    if valid(target):
        return target
    fd, path = tempfile.mkstemp(prefix="v10-", suffix=".partial", dir=cache)
    partial = Path(path)
    try:
        count = 0
        digest = hashlib.sha256()
        deadline = time.monotonic() + 18
        with os.fdopen(fd, "wb") as output:
            url = f"https://raw.githubusercontent.com/Tadashikid/cropcurve/{V10_REV}/models/{filename}"
            req = urllib.request.Request(url, headers={"User-Agent": "CropCurve-v10"})
            with urllib.request.urlopen(req, timeout=8) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    count += len(chunk)
                    if count > size or time.monotonic() > deadline:
                        raise ValueError("V10 asset exceeded the expected size or download time")
                    digest.update(chunk)
                    output.write(chunk)
        if count != size or digest.hexdigest() != sha:
            raise ValueError("Downloaded V10 asset checksum mismatch")
        os.replace(partial, target)
        return target
    finally:
        partial.unlink(missing_ok=True)
