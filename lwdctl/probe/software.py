"""Discover local software without importing packages or running setup scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _paths(name: str) -> list[Path]:
    value = os.environ.get(name, "")
    if name == "LD_PRELOAD":
        value = os.pathsep.join(value.split())
    return [p for p in map(Path, value.split(os.pathsep)[:64]) if p.is_absolute()]


def _present(path: Path, *, directory: bool = False) -> bool:
    # Python < 3.14 may raise PermissionError for another user's directory.
    try:
        return path.is_dir() if directory else path.is_file()
    except OSError:
        return False


def _children(root: Path, warnings: list[str]) -> list[Path]:
    # Only enumerate immediate entries, even on Python versions where iterdir
    # materializes the whole directory. Never walk a home or model tree.
    children = []
    try:
        with os.scandir(root) as entries:
            for index, entry in enumerate(entries):
                if index == 128:
                    warnings.append(f"{root}: stopped after 128 entries")
                    break
                if not entry.name.startswith(".") and entry.is_dir():
                    children.append(Path(entry.path))
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError as exc:
        warnings.append(f"{root}: {exc.strerror}")
    return sorted(children)


def _record(paths: list[str], path: Path) -> None:
    # Collapse e.g. toolkit/latest and the corresponding version directory.
    try:
        real = str(path.resolve(strict=True))
    except (OSError, RuntimeError):
        return
    if real not in paths:
        paths.append(real)


def probe_repos() -> dict[str, list[str]]:
    roots = [Path.cwd(), Path(__file__).resolve().parents[3]]
    roots += [Path(p) for p in sys.path[:64] if p and Path(p).is_absolute()]
    roots += _paths("PYTHONPATH") + _paths("VLLM_REPO") + _paths("ASCEND_REPO")
    roots += [Path(p) for p in ("/vllm-workspace", "/workspace", "/home", "/opt")]
    roots += _paths("HOME")
    repos = {"vllm": [], "vllm-ascend": []}
    for root in dict.fromkeys(roots):
        for name, paths in repos.items():
            for repo in (root, root / name, root.parent / name):
                if not _present(repo / name.replace("-", "_"), directory=True):
                    continue
                if _present(repo / ".git", directory=True) or _present(repo / ".git"):
                    _record(paths, repo)
    return repos


def probe_software() -> dict:
    warnings: list[str] = []
    ucx: list[str] = []
    jemalloc: list[str] = []
    cann: list[str] = []
    models: dict[str, list[str]] = {}
    home = Path("/home")
    homes = _children(home, warnings)
    bases = list(dict.fromkeys([*_paths("HOME"), home, *homes]))
    ascend = Path("/usr/local/Ascend")
    installs = _paths("ASCEND_HOME_PATH") + _paths("ASCEND_TOOLKIT_HOME")
    installs += [ascend / "ascend-toolkit/latest", ascend / "cann/latest"]
    installs += [p for p in _children(ascend, warnings) if p.name.startswith("cann-")]
    for root in installs:
        if any(
            _present(root / d, directory=True)
            for d in ("lib64", "aarch64-linux", "x86_64-linux")
        ):
            _record(cann, root)

    libraries = _paths("LD_LIBRARY_PATH")
    for path in _paths("LD_PRELOAD"):
        if path.name.startswith("libjemalloc.so") and _present(path):
            _record(jemalloc, path)
    for path in cann:
        libraries.extend(
            Path(path) / d
            for d in ("lib64", "aarch64-linux/lib64", "x86_64-linux/lib64")
        )
    prefixes = (
        _paths("UCX_HOME")
        + _paths("UCX_ROOT")
        + [Path("/opt/ucx"), Path("/usr/local/ucx")]
    )
    prefixes += [base / rel for base in bases for rel in ("ucx", "ucx/ucx")]
    libraries.extend(root / d for root in prefixes for d in ("lib", "lib64"))
    libraries.extend(
        Path(p)
        for p in (
            "/usr/local/lib",
            "/usr/local/lib64",
            "/usr/lib",
            "/usr/lib64",
            "/usr/lib/aarch64-linux-gnu",
            "/usr/lib/x86_64-linux-gnu",
        )
    )
    for lib in dict.fromkeys(libraries):
        if _present(lib / "libucp.so") or _present(lib / "libucp.so.0"):
            _record(ucx, lib)
        for name in ("libjemalloc.so", "libjemalloc.so.2"):
            if _present(lib / name):
                _record(jemalloc, lib / name)

    mounts = _paths("WEIGHTS_ROOT") + [
        Path(p) for p in ("/weight", "/weights", "/models", "/home/extra")
    ]
    # Do not enumerate arbitrary users' model collections under /home.
    mounts += [
        base / d
        for base in [*_paths("HOME")[:1], home / "nightshift"]
        for d in ("weight", "weights", "models")
    ]
    candidates = _paths("MODEL_PATH") + homes
    for mount in dict.fromkeys(mounts):
        candidates.extend(_children(mount, warnings))
    for model in candidates:
        if _present(model / "config.json"):
            _record(models.setdefault(model.name, []), model)
    return {
        "ucx": ucx,
        "jemalloc": jemalloc,
        "cann": cann,
        "repos": probe_repos(),
        "models": models,
        "warnings": warnings,
    }
