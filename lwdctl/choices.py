"""One-off launch choices, applied before topology compilation."""

import re
from argparse import ArgumentParser, BooleanOptionalAction
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml

PACKAGE = Path(__file__).resolve().parent


def add_options(parser: ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--centralized", dest="mode", action="store_const", const="centralized"
    )
    mode.add_argument("--lwd", dest="mode", action="store_const", const="lwd")
    placement = parser.add_mutually_exclusive_group(required=True)
    placement.add_argument(
        "--role",
        choices=("edge", "cloud"),
        help="probe this container and generate one local member",
    )
    parser.add_argument("--transport-ip")
    parser.add_argument("--management-ip")
    parser.add_argument("--rdma", metavar="DEVICE:PORT")
    parser.add_argument("--ucx-lib", type=Path)
    parser.add_argument("--jemalloc", type=Path)
    placement.add_argument(
        "--dynamic",
        metavar="ROLE-ID",
        help="one dynamic host, e.g. edge-194 or cloud-189",
    )
    parser.add_argument("--name", help="dynamic member name (defaults to ROLE-ID)")
    parser.add_argument(
        "--cloud-cidr",
        action="append",
        help="dynamic edge: allowed cloud candidates (repeatable)",
    )
    placement.add_argument(
        "--hosts", help="edge IDs-cloud IDs (194-189); centralized: cloud ID only (189)"
    )
    parser.add_argument(
        "--link",
        choices=("instance", "request", "static"),
        help="UCX: scan, gateway on-demand, or legacy static",
    )
    parser.add_argument(
        "--gateway",
        metavar="URL",
        help="full chat completion URL; required only with --link request",
    )
    parser.add_argument("--data-plane", choices=("host", "device"))
    parser.add_argument("--scene", choices=("lwd_cluster", "edge_share"))
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--apc", action=BooleanOptionalAction)
    parser.add_argument("--cloud-tp", type=int, help="override only TP; DP stays fixed")
    parser.add_argument("--cloud-dp", type=int)
    parser.add_argument("--edge-device", metavar="ID")
    parser.add_argument("--cloud-devices", metavar="ID[,ID...]")
    parser.add_argument("--early-recv", action=BooleanOptionalAction)
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="PATH=VALUE"
    )


def host_files(
    hosts: str,
    central: bool,
    dynamic: bool = False,
    host_dir: Path | None = None,
) -> dict[str, list[Path]]:
    if dynamic:
        if not isinstance(hosts, str) or not re.fullmatch(
            r"(edge|cloud)-[0-9]+", hosts
        ):
            raise ValueError("expected one dynamic host, e.g. edge-194 or cloud-189")
        groups = [hosts.split("-")]
    elif central:
        if not isinstance(hosts, str) or not re.fullmatch(r"[0-9]+", hosts):
            raise ValueError("centralized expects only a cloud ID, e.g. --hosts 189")
        groups = [("cloud", hosts)]
    else:
        if not isinstance(hosts, str) or not re.fullmatch(
            r"[0-9]+(?:,[0-9]+)*-[0-9]+(?:,[0-9]+)*", hosts
        ):
            raise ValueError(
                "expected edge IDs-cloud IDs (194-189); centralized: cloud ID only (189)"
            )
        groups = zip(("edge", "cloud"), hosts.split("-"))
    root = host_dir or PACKAGE / "hosts"
    result = {}
    for role, group in groups:
        ids = group.split(",")
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate {role} host")
        result[role] = [root / f"{role}-{i}.yaml" for i in ids]
        for path in result[role]:
            if not path.is_file():
                raise ValueError(f"unknown host: {path.stem}")
    return result


def _override(groups: dict, plan: dict | None, expression: str, loader: type) -> None:
    path, sep, raw = expression.partition("=")
    keys = path.split(".")
    if not sep or not raw.strip() or not all(keys):
        raise ValueError(f"expected --set PATH=VALUE: {expression}")
    value = yaml.load(raw, Loader=loader)
    if keys[0] == "deployment":
        if (
            plan is None
            or len(keys) < 2
            or keys[1] in {"edges", "clouds", "scene", "data_plane_comm", "name"}
        ):
            raise ValueError(f"unsupported deployment override: {path}")
        targets = [plan]
        keys.pop(0)
    else:
        role = keys.pop(0) if keys[0] in ("edge", "cloud") else None
        if role:
            targets = groups.get(role, [])
            if keys and keys[0].isdecimal():
                index = int(keys.pop(0))
                targets = targets[index : index + 1]
        else:
            targets = [spec for group in groups.values() for spec in group]
        if not targets or not keys:
            raise ValueError(f"no matching host or field: {path}")
        if keys[0] == "args" and len(keys) >= 2:
            keys[1] = keys[1].replace("_", "-")
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]*", keys[1]) or keys[1] in {
                "tp",
                "dp",
                "tensor-parallel-size",
                "data-parallel-size",
            }:
                raise ValueError(f"invalid or managed argument: {path}")
        elif keys[0] == "env" and len(keys) == 2:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", keys[1]) or keys[1] in {
                "ASCEND_RT_VISIBLE_DEVICES",
                "CLOUD_DEVICES",
                "EDGE_DEVICE",
            }:
                raise ValueError(
                    f"invalid or managed environment variable: {path}; use device options for card selection"
                )
        elif not (
            role
            and len(keys) == 1
            and (
                keys[0] in {"model", "devices", "tp", "dp"}
                or (keys[0] == "host" and plan is not None)
            )
            and value is not None
        ):
            raise ValueError(
                f"unsupported override: {path}; use [edge.|cloud.][args|env].KEY, role fields or deployment.KEY"
            )
    for obj in targets:
        for key in keys[:-1]:
            if not isinstance(obj, dict):
                raise TypeError(f"not a mapping: {path}")
            if value is None and key not in obj:
                break
            obj = obj.setdefault(key, {})
        else:
            if not isinstance(obj, dict):
                raise TypeError(f"not a mapping: {path}")
            if value is None:
                obj.pop(keys[-1], None)
            else:
                obj[keys[-1]] = deepcopy(value)


@dataclass(frozen=True)
class Choices:
    edge_device: str | None = None
    cloud_devices: str | None = None
    mode: str | None = None
    hosts: str | None = None
    cloud_tp: int | None = None
    cloud_dp: int | None = None
    early_recv: bool | None = None
    overrides: tuple[str, ...] = ()
    scene: str | None = None
    dynamic: str | None = None
    name: str | None = None
    cloud_cidrs: tuple[str, ...] = ()
    data_plane: str | None = None
    max_model_len: int | None = None
    apc: bool | None = None
    link: str | None = None
    gateway: str | None = None
    role: str | None = None

    def apply(self, groups: dict, plan: dict | None, loader: type) -> None:
        if self.role == "cloud" and self.gateway is not None:
            raise ValueError("--gateway belongs on the request edge only")
        if self.link == "request" and self.role != "cloud" and not self.gateway:
            raise ValueError("--link request requires --gateway URL")
        if self.gateway is not None:
            if self.link != "request":
                raise ValueError("--gateway requires --link request")
            parsed = urlsplit(self.gateway)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username is not None
                or parsed.query
                or parsed.fragment
                or parsed.port == 0
                or not parsed.path.endswith("/v1/chat/completions")
                or any(c.isspace() for c in self.gateway)
            ):
                raise ValueError(
                    "--gateway expects a full HTTP(S) /v1/chat/completions URL without credentials, query or fragment"
                )
        if self.max_model_len is not None and self.max_model_len < 1:
            raise ValueError("--max-model-len must be positive")
        if self.dynamic:
            plan["name"] = self.name or self.dynamic
            if self.cloud_cidrs:
                plan["discovery"] = {"cloud_cidrs": list(self.cloud_cidrs)}
        elif self.role and plan is not None:
            if self.cloud_cidrs:
                if self.role != "edge" or self.link != "instance":
                    raise ValueError("--cloud-cidr requires an instance edge")
                plan["discovery"] = {"cloud_cidrs": list(self.cloud_cidrs)}
        elif self.name or self.cloud_cidrs:
            raise ValueError(
                "--name and --cloud-cidr require --dynamic or a local LWD member"
            )
        if self.early_recv is not None:
            if plan is None:
                raise ValueError("--early-recv is LWD-only")
            plan["feature_ctrl"]["enable_early_recv"] = self.early_recv
        for role, fields in (
            ("edge", {"devices": self.edge_device}),
            (
                "cloud",
                {
                    "devices": self.cloud_devices,
                    "tp": self.cloud_tp,
                    "dp": self.cloud_dp,
                },
            ),
        ):
            selected = {k: v for k, v in fields.items() if v is not None}
            if selected and role not in groups:
                raise ValueError(f"no {role} selected for {list(selected)}")
            for spec in groups.get(role, []):
                spec.update(selected)
                if self.max_model_len is not None:
                    spec["args"]["max-model-len"] = self.max_model_len
                if self.apc is not None:
                    spec["args"]["enable-prefix-caching"] = self.apc
        for expression in self.overrides:
            _override(groups, plan, expression, loader)


def select_devices(spec: dict) -> None:
    role = spec["role"]
    tp, dp = spec["tp"], spec["dp"]
    if any(type(n) is not int or n < 1 for n in (tp, dp)):
        raise ValueError(f"{role} TP and DP must be positive integers")
    ids = [item.strip() for item in str(spec.pop("devices")).split(",")]
    if not all(re.fullmatch(r"0|[1-9][0-9]*", item) for item in ids) or len(
        set(ids)
    ) != len(ids):
        raise ValueError(f"expected distinct numeric {role} device IDs")
    if role == "edge" and len(ids) != 1:
        raise ValueError("select a single edge device")
    if tp * dp > len(ids):
        raise ValueError(
            f"{role} TP={tp} x DP={dp} needs {tp * dp} devices, only {len(ids)} visible"
        )
    spec["env"]["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(ids)
