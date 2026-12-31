"""Capture facts in the current container, without reading a host inventory."""

import socket
from datetime import UTC, datetime
from pathlib import Path

from lwdctl.versions import _git

from .network import probe_network
from .software import probe_software


def probe() -> dict:
    software = probe_software()
    revisions = software["revisions"] = {}
    for paths in software["repos"].values():
        for path in paths:
            try:
                revisions[path] = {
                    "branch": _git(Path(path), "branch", "--show-current"),
                    "commit": _git(Path(path), "rev-parse", "--verify", "HEAD"),
                }
            except (OSError, ValueError):
                software["warnings"].append(f"cannot determine Git revision: {path}")
    return {
        "hostname": socket.gethostname(),
        "captured_at": datetime.now(UTC).isoformat(),
        "network": probe_network(),
        "software": software,
    }
