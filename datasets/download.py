"""Download a file and check that it arrived intact."""

import gzip
import hashlib
import shutil
import urllib.error
import urllib.request
from pathlib import Path

CHUNK = 1 << 20


def checksum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as file:
        while chunk := file.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: Path, md5: str) -> None:
    """Save url to path, unless an intact copy is already there."""
    if path.exists() and checksum(path) == md5:
        print(f"{path.name} is already there")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as file:
            total, done = int(response.headers.get("Content-Length", 0)), 0
            while chunk := response.read(CHUNK):
                file.write(chunk)
                done += len(chunk)
                share = f" of {total / 1e6:.0f}" if total else ""
                print(f"\r{path.name}: {done / 1e6:.0f}{share} MB", end="", flush=True)
            print()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"\nCould not download {url}\n{error}\nRun the command again.") from None
    if checksum(partial) != md5:
        partial.unlink()
        raise SystemExit(f"{path.name} arrived damaged and was deleted. Run the command again.")
    partial.rename(path)


def unpack(archive: Path, path: Path) -> None:
    """Unpack a .gz file."""
    with gzip.open(archive, "rb") as source, open(path, "wb") as target:
        shutil.copyfileobj(source, target)
