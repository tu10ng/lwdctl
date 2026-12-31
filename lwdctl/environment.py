"""Resolve one local launch from a fresh probe. Never cache host decisions."""

import os
from pathlib import Path

from .probe.network import select_network


def unique(options, flag):
    if len(options) != 1:
        raise ValueError(
            f"select {flag}; candidates: {', '.join(options) or 'none detected'}"
        )
    return options[0]


def trusted(path: Path) -> bool:
    if os.name != "posix":
        return False
    path = path.resolve()
    for component in (path, *path.parents):
        stat = component.stat()
        if stat.st_uid not in (0, os.geteuid()) or stat.st_mode & 0o022:
            return False
    return True


def local_machine(snapshot, args):
    info = snapshot["network"]
    software = snapshot["software"]
    net = select_network(info, args.transport_ip, args.management_ip, args.rdma)
    ucx = args.ucx_lib or Path(unique(software["ucx"], "--ucx-lib"))
    ucx = ucx.resolve(strict=True)
    libs = [
        ucx / name for name in ("libucp.so", "libucp.so.0") if (ucx / name).is_file()
    ]
    if not libs:
        raise ValueError(f"no libucp.so or libucp.so.0 in {ucx}")
    if not args.ucx_lib and not all(trusted(lib) for lib in [ucx, *libs]):
        raise ValueError(
            f"check UCX directory ownership and explicitly approve with --ucx-lib {ucx}"
        )
    prepend = {"LD_LIBRARY_PATH": str(ucx)}
    jemalloc = args.jemalloc
    if not jemalloc and software["jemalloc"]:
        jemalloc = Path(unique(software["jemalloc"], "--jemalloc"))
        if not trusted(jemalloc):
            raise ValueError(
                f"check library ownership and explicitly approve with --jemalloc {jemalloc}"
            )
    if jemalloc:
        if not jemalloc.is_file():
            raise ValueError(f"no jemalloc library at {jemalloc}")
        prepend["LD_PRELOAD"] = str(jemalloc.resolve())
    if any(":" in p or any(c.isspace() for c in p) for p in prepend.values()):
        raise ValueError("library paths must not contain whitespace or colons")
    return {
        **net,
        "devices": ",".join(info["devices"]),
        "prepend": prepend,
        "ucx": {"env": {"UCX_NET_DEVICES": net["ucx_net_devices"]}},
    }


def resolve_local(spec, snapshot):
    role = spec["role"]
    visible = snapshot["network"]["devices"]
    ids = spec["devices"]
    if ids is None:
        if not visible:
            raise ValueError(
                "no visible NPU IDs; check device mapping or specify --edge-device / --cloud-devices"
            )
        ids = (
            ",".join(visible[: spec["tp"] * spec["dp"]])
            if all(type(spec[k]) is int for k in ("tp", "dp"))
            else ""
        )
    if visible and any(i.strip() not in visible for i in str(ids).split(",")):
        raise ValueError(f"{role}: devices {ids} outside visible IDs {visible}")
    spec["devices"] = ids
    model = Path(spec["model"])
    default_model = spec.pop("recipe_model")
    if not (model / "config.json").is_file():
        if default_model != spec["model"]:
            raise ValueError(f"missing {model}/config.json")
        candidates = snapshot["software"]["models"].get(model.name, [])
        spec["model"] = unique(candidates, f"--set {role}.model=PATH for {model.name}")
