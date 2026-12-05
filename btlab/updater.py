"""In-app auto-updater for btlab.exe.

How updates are published: push a version tag (e.g. `git tag v0.2.0 && git push origin v0.2.0`).
GitHub Actions builds btlab.exe and attaches it, plus btlab.exe.sha256, to a GitHub Release.

How the app updates itself:
  1. asks the GitHub Releases API for the latest release of the repo,
  2. if its version is newer, downloads btlab.exe next to the running one (btlab.exe.new),
  3. verifies the SHA-256 checksum published with the release,
  4. renames the running btlab.exe -> btlab.exe.old (Windows allows renaming a running EXE),
     moves the new file into place and restarts it with the same arguments.
  5. the next start deletes btlab.exe.old. If anything fails the old EXE is put back.

Only the EXE is replaced: data_cache/, logs/, reports/ and btlab_config.yaml are never touched.

Settings (optional) in btlab_config.yaml:
    update:
      repo: Jonlines94/backtest     # where releases are published
      check_on_start: true          # menu shows "update available"
      auto_install: true            # auto/scheduled runs install updates unattended
      token: ""                     # only needed if the repo is made private
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import requests

from .version import __version__

DEFAULT_REPO = "Jonlines94/backtest"
ASSET = "btlab.exe"
TIMEOUT = 15


def settings(conf: dict | None) -> dict:
    s = {"repo": DEFAULT_REPO, "check_on_start": True, "auto_install": True, "token": ""}
    s.update(((conf or {}).get("update") or {}))
    return s


def parse_version(v: str) -> tuple:
    nums = [int(x) for x in re.findall(r"\d+", str(v).split("-")[0].split("+")[0])[:3]]
    return tuple(nums + [0] * (3 - len(nums)))


def is_newer(remote: str, local: str = __version__) -> bool:
    return parse_version(remote) > parse_version(local)


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _headers(token: str = "") -> dict:
    h = {"Accept": "application/vnd.github+json", "User-Agent": "btlab-updater"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def latest_release(repo: str = DEFAULT_REPO, token: str = "") -> dict | None:
    """Return {'version', 'notes', 'url', 'sha256_url', 'size', 'page'} for the newest release, or None."""
    api = os.environ.get("BTLAB_UPDATE_API", "https://api.github.com")  # override only for testing
    r = requests.get(f"{api}/repos/{repo}/releases/latest", headers=_headers(token), timeout=TIMEOUT)
    if r.status_code == 404:
        return None  # no releases published yet
    r.raise_for_status()
    rel = r.json()
    assets = {a["name"]: a for a in rel.get("assets", [])}
    if ASSET not in assets:
        return None
    a = assets[ASSET]
    sha = assets.get(ASSET + ".sha256")
    return {"version": rel["tag_name"].lstrip("vV"), "notes": (rel.get("body") or "").strip(),
            "url": a["url"] if token else a["browser_download_url"], "size": a.get("size"),
            "sha256_url": (sha["url"] if token else sha["browser_download_url"]) if sha else None,
            "page": rel.get("html_url", "")}


PUBLISH_HELP = ("To publish one: on GitHub open the repo > Actions > Build btlab.exe > Run workflow, "
                "type a version number higher than {v} (e.g. 0.2.0) and click Run. About 5 minutes later "
                "every copy of btlab will offer the update.")


def check_status(conf: dict | None = None) -> dict:
    """Like check(), but says WHY there is no update: {'status', 'release', 'message'}.

    status: 'update' | 'latest' | 'no_releases' | 'error'
    """
    s = settings(conf)
    try:
        rel = latest_release(s["repo"], s["token"])
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        hint = " (GitHub rate limit - try again in an hour)" if code == 403 else ""
        msg = f"GitHub answered HTTP {code}{hint} for {s['repo']}."
        _log(f"update check failed: {msg}")
        return {"status": "error", "release": None, "message": msg}
    except Exception as e:
        msg = f"Couldn't reach GitHub to check for updates ({type(e).__name__}: {e}). Check your internet connection."
        _log(f"update check failed: {msg}")
        return {"status": "error", "release": None, "message": msg}
    if rel is None:
        return {"status": "no_releases", "release": None,
                "message": f"No update has been published yet for {s['repo']} (you have version {__version__}).\n\n"
                           + PUBLISH_HELP.format(v=__version__)}
    if is_newer(rel["version"]):
        return {"status": "update", "release": rel,
                "message": f"Version {rel['version']} is available (you have {__version__})."}
    return {"status": "latest", "release": rel,
            "message": f"You have the latest version ({__version__}). Newest published: {rel['version']}."}


def check(conf: dict | None = None) -> dict | None:
    """Newest release if it is newer than this build, else None. Never raises."""
    s = settings(conf)
    try:
        rel = latest_release(s["repo"], s["token"])
    except Exception as e:
        _log(f"update check failed: {e}")
        return None
    if rel and is_newer(rel["version"]):
        return rel
    return None


def _download(url: str, dest: Path, token: str = "", progress: bool = True) -> None:
    h = _headers(token)
    if token:
        h["Accept"] = "application/octet-stream"
    with requests.get(url, headers=h, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if progress and total:
                    print(f"\r  downloading {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    if progress:
        print()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def swap_in(exe: Path, new: Path) -> Path:
    """Replace `exe` with `new`, keeping the old file as exe.old. Restores on failure."""
    old = exe.with_name(exe.name + ".old")
    if old.exists():
        old.unlink()
    exe.rename(old)  # allowed on Windows even while exe is running
    try:
        new.replace(exe)
    except Exception:
        old.rename(exe)  # roll back
        raise
    return old


def install(rel: dict, conf: dict | None = None, restart: bool = True, exe: Path | None = None) -> bool:
    """Download, verify and swap in the new EXE; optionally restart into it."""
    s = settings(conf)
    if exe is None:
        if not frozen():
            print("  Running from source - update with:  git pull  (then pip install -e .)")
            return False
        exe = Path(sys.executable).resolve()
    new = exe.with_name(exe.name + ".new")
    print(f"  Updating btlab {__version__} -> {rel['version']} ...")
    _log(f"update {__version__} -> {rel['version']} started")
    try:
        _download(rel["url"], new, s["token"])
        if rel.get("size") and new.stat().st_size != rel["size"]:
            raise RuntimeError("downloaded file size does not match the release")
        if rel.get("sha256_url"):
            tmp = exe.with_name(exe.name + ".sha256")
            _download(rel["sha256_url"], tmp, s["token"], progress=False)
            expected = tmp.read_text().split()[0].strip().lower()
            tmp.unlink()
            if _sha256(new) != expected:
                raise RuntimeError("checksum mismatch - download corrupted, update aborted")
        try:
            os.chmod(new, os.stat(exe).st_mode)  # keep the executable permission (macOS/Linux)
        except OSError:
            pass
        swap_in(exe, new)
    except Exception as e:
        if new.exists():
            new.unlink()
        _log(f"update failed: {e}")
        print(f"  Update failed: {e}\n  Still running {__version__}.")
        return False
    _log(f"update to {rel['version']} installed")
    print(f"  Installed btlab {rel['version']}.")
    if restart:
        relaunch(exe)
    return True


def relaunch(exe: Path) -> None:
    """Start the new EXE with the same arguments and exit this one."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("_MEI", "_PYI"))}
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"  # new EXE must unpack itself, not reuse our temp dir
    print("  Restarting...\n")
    try:
        subprocess.Popen([str(exe), *sys.argv[1:]], env=env, close_fds=True)
    except OSError as e:
        _log(f"restart after update failed: {e}")
        print(f"  Update installed, but btlab could not restart itself ({e}). Please start it again.")
        return
    import logging
    logging.shutdown()
    os._exit(0)  # also works from the desktop app's background thread


def cleanup_old() -> None:
    """Delete the previous EXE left behind by an update (called at start-up)."""
    if not frozen():
        return
    old = Path(sys.executable).resolve().with_name(Path(sys.executable).name + ".old")
    try:
        if old.exists():
            old.unlink()
    except OSError:
        pass  # still locked by the old process for a moment - next start will remove it


def auto_update(conf: dict | None = None) -> None:
    """Unattended: for auto mode / scheduled runs. Installs and restarts if allowed."""
    s = settings(conf)
    if not (frozen() and s["auto_install"]):
        return
    rel = check(conf)
    if rel:
        install(rel, conf, restart=True)


def _log(msg: str) -> None:
    try:
        from .journal import log
        log().info(msg)
    except Exception:
        pass
