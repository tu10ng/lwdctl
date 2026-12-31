"""Read local container network and Ascend visibility without contacting peers."""

from __future__ import annotations

import json
import os
import re
import socket
import struct
import subprocess
from ipaddress import IPv4Address
from pathlib import Path


def _run(*args: str) -> str:
    try:
        return subprocess.check_output(
            args, stderr=subprocess.DEVNULL, timeout=5, text=True, errors="replace"
        )
    except (OSError, subprocess.SubprocessError):
        return ""


def _primary_ipv4() -> dict[str, list[str]]:
    # Minimal Linux images may omit iproute2. SIOCGIFADDR returns one IP per NIC.
    try:
        import fcntl
    except ImportError:
        return {}
    result = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for _, nic in socket.if_nameindex():
            try:
                req = struct.pack("256s", os.fsencode(nic))
                addr = fcntl.ioctl(sock.fileno(), 0x8915, req)
            except OSError:
                continue
            if nic != "lo":
                result[nic] = [socket.inet_ntoa(addr[20:24])]
    return result


def _interfaces(warnings: list[str]) -> dict[str, list[str]]:
    try:
        rows = json.loads(_run("ip", "-j", "-4", "addr", "show", "up"))
        return {
            row["ifname"]: addresses
            for row in rows
            if (
                addresses := [
                    a["local"]
                    for a in row.get("addr_info", [])
                    if a.get("scope") == "global"
                ]
            )
        }
    except (ValueError, KeyError, TypeError, AttributeError):
        warnings.append(
            "ip -j unavailable; only primary IPv4 addresses can be detected"
        )
        try:
            return _primary_ipv4()
        except OSError:
            return {}


def _rdma_links() -> list[dict[str, str]]:
    links = set()
    for line in _run("rdma", "link", "show").splitlines():
        match = re.search(r"\blink (\S+)/(\d+) .*?\bnetdev (\S+)", line)
        if match and "state DOWN" not in line:
            device, port, nic = match.groups()
            links.add((f"{device}:{port}", nic))
    if not links:
        # Map each RDMA port via the kernel's GID attributes, not PCI name guesses.
        for port in Path("/sys/class/infiniband").glob("*/ports/*"):
            try:
                state = port / "state"
                if state.exists() and "ACTIVE" not in state.read_text():
                    continue
                for entry in (port / "gid_attrs/ndevs").glob("*"):
                    try:
                        nic = entry.read_text().strip()
                    except OSError:
                        continue
                    if nic:
                        links.add((f"{port.parents[1].name}:{port.name}", nic))
            except OSError:
                continue
    return [{"device": device, "nic": nic} for device, nic in sorted(links)]


def _devices(warnings: list[str]) -> list[str]:
    for name in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "all":
            continue
        ids = [item.strip() for item in raw.split(",")]
        if all(re.fullmatch(r"0|[1-9][0-9]*", item) for item in ids):
            return list(dict.fromkeys(ids))
        warnings.append(f"{name} does not specify a numeric device list")
        return []
    ids = [
        node.name.removeprefix("davinci")
        for node in Path("/dev").glob("davinci[0-9]*")
        if re.fullmatch(r"davinci[0-9]+", node.name)
    ]
    if not ids:
        ids = re.findall(r"NPU ID\s*:\s*(\d+)", _run("npu-smi", "info", "-l"))
        if ids:
            warnings.append("npu-smi reports physical NPU IDs, not runtime visibility")
    return sorted(set(ids), key=int)


def probe_network() -> dict:
    warnings = []
    info = {
        "interfaces": _interfaces(warnings),
        "rdma": _rdma_links(),
        "devices": _devices(warnings),
        "warnings": warnings,
    }
    for key, label in (
        ("interfaces", "non-loopback IPv4 interfaces"),
        ("rdma", "RDMA port to netdev mappings"),
        ("devices", "visible Ascend devices"),
    ):
        if not info[key]:
            warnings.append(f"no {label} detected")
    return info


def _choose(label: str, values: set[str], requested: str | None) -> str:
    if requested is not None and requested in values:
        return requested
    if requested is None and len(values) == 1:
        return next(iter(values))
    options = ", ".join(sorted(values)) or "none detected"
    raise ValueError(f"select {label}; candidates: {options}")


def select_network(info: dict, transport=None, management=None, rdma=None) -> dict:
    """Resolve a local transport/RDMA pair and management endpoint, never by order."""
    addresses = {
        (nic, ip)
        for nic, ips in info["interfaces"].items()
        for ip in ips
        if not IPv4Address(ip).is_loopback
    }
    links = {(item["device"], item["nic"]) for item in info["rdma"]}
    if rdma is not None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+:[1-9][0-9]*", rdma):
            raise ValueError("expected RDMA device:port, e.g. mlx5_0:1")
        if links:
            _choose("RDMA device:port", {d for d, _ in links}, rdma)
            links = {(d, n) for d, n in links if d == rdma}
        else:
            links = {(rdma, n) for n, ip in addresses if ip == transport}
    candidates = {(n, ip) for n, ip in addresses if any(n == nic for _, nic in links)}
    if not candidates:
        raise ValueError(
            "no RDMA mapping with local IPv4; check network namespace and RDMA "
            f"visibility or specify transport IP and device:port; interfaces: {info['interfaces']}, RDMA: {info['rdma']}"
        )
    host = _choose("transport IP", {ip for _, ip in candidates}, transport)
    nics = {n for n, ip in candidates if ip == host}
    device = _choose("RDMA device:port", {d for d, n in links if n in nics}, rdma)
    data_nic = _choose(
        "transport NIC", {n for d, n in links if d == device and n in nics}, None
    )
    ips = {ip for _, ip in addresses}
    if management is None:
        ips = {ip for n, ip in addresses if n != data_nic} or ips
    mgmt_ip = _choose("management IP", ips, management)
    nic = _choose("management NIC", {n for n, ip in addresses if ip == mgmt_ip}, None)
    return {
        "host": host,
        "nic": nic,
        "management_ip": mgmt_ip,
        "ucx_net_devices": f"{device},{data_nic}",
    }
