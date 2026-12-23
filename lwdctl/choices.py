"""One-off launch choices, applied before topology compilation."""

import re
from argparse import ArgumentParser, BooleanOptionalAction
from dataclasses import dataclass
from pathlib import Path

import yaml


def add_options(parser: ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--centralized", dest="mode", action="store_const", const="centralized"
    )
    mode.add_argument("--lwd", dest="mode", action="store_const", const="lwd")
    placement = parser.add_mutually_exclusive_group()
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
    placement.add_argument("--hosts", help="edge IDs-cloud IDs, e.g. 194,18-189,232")
    parser.add_argument("--data-plane", choices=("host", "device"))
    parser.add_argument("--scene", choices=("lwd_cluster", "edge_share"))
    parser.add_argument("--cloud-tp", type=int)
    parser.add_argument("--cloud-dp", type=int)
    parser.add_argument("--early-recv", action=BooleanOptionalAction)
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="PATH=VALUE"
    )


def recipe_file(name: str, mode: str | None) -> Path:
    path = Path(name)
    if path.suffix or path.parent != Path(".") or path.is_file():
        return path
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("expected a model name or recipe path")
    stem = name.removesuffix("-central") if mode else name
    if mode == "centralized":
        stem += "-central"
    path = Path("recipes") / f"{stem}.yaml"
    if not path.is_file():
        raise ValueError(
            f"no recipe {path}; run from the lwdctl checkout or supply a YAML path"
        )
    return path


def host_files(
    recipe: Path, hosts: str, central: bool, dynamic: bool = False
) -> dict[str, list[Path]]:
    if dynamic:
        if not isinstance(hosts, str) or not re.fullmatch(
            r"(edge|cloud)-[0-9]+", hosts
        ):
            raise ValueError("expected one dynamic host, e.g. edge-194 or cloud-189")
        groups = [hosts.split("-")]
    else:
        if not isinstance(hosts, str) or not re.fullmatch(
            r"[0-9]+(?:,[0-9]+)*-[0-9]+(?:,[0-9]+)*", hosts
        ):
            raise ValueError("expected edge IDs-cloud IDs, e.g. 194,18-189,232")
        groups = zip(("edge", "cloud"), hosts.split("-"))
    root = next(
        (p / "hosts" for p in recipe.resolve().parents if (p / "hosts").is_dir()),
        Path("recipes/hosts"),
    )
    result = {}
    for role, group in groups:
        ids = group.split(",")
        if central and len(ids) != 1:
            raise ValueError("centralized expects a single host pair")
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate {role} host")
        result[role] = [root / f"{role}-{i}.yaml" for i in ids]
        for path in result[role]:
            if not path.is_file():
                raise ValueError(f"unknown host: {path.stem}")
    return result


def _override(cfg: dict, expression: str, loader: type) -> None:
    path, sep, raw = expression.partition("=")
    keys = path.split(".")
    if not sep or not raw.strip() or len(keys) < 2 or any(not k for k in keys):
        raise ValueError(f"expected --set PATH=VALUE: {expression}")
    if keys[0] not in {"instances", "common", "ucx", "deployment"}:
        raise ValueError(f"unsupported override: {path}")
    if keys[0] == "instances" and (len(keys) < 3 or keys[1] not in cfg["instances"]):
        raise ValueError(f"unknown instance override: {path}")
    if keys[0] not in cfg and keys[0] != "common":
        raise ValueError(f"no {keys[0]} in this recipe")
    value = yaml.load(raw, Loader=loader)
    obj = cfg
    for key in keys[:-1]:
        if isinstance(obj, dict):
            obj = obj.setdefault(key, {})
        elif isinstance(obj, list) and key.isdecimal() and int(key) < len(obj):
            obj = obj[int(key)]
        else:
            raise ValueError(f"invalid override path: {path}")
    key = keys[-1]
    if not isinstance(obj, dict):
        raise TypeError(f"expected a mapping at {path}")
    if value is None:
        obj.pop(key, None)
    else:
        obj[key] = value


@dataclass(frozen=True)
class Choices:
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

    def apply(self, cfg: dict, loader: type) -> None:
        central = cfg.get("mode") == "centralized"
        if self.dynamic:
            plan = cfg["deployment"]
            plan["name"] = self.name or self.dynamic
            if self.cloud_cidrs:
                plan.setdefault("discovery", {})["cloud_cidrs"] = list(self.cloud_cidrs)
        elif self.name or self.cloud_cidrs:
            raise ValueError("--name and --cloud-cidr require --dynamic")
        if self.data_plane:
            if central:
                raise ValueError("--data-plane is LWD-only")
            cfg["deployment"]["data_plane_comm"] = self.data_plane
        if self.scene:
            if central:
                raise ValueError("--scene is LWD-only")
            cfg["deployment"]["scene"] = self.scene
        if self.early_recv is not None:
            if central:
                raise ValueError("--early-recv is LWD-only")
            cfg.setdefault("deployment", {}).setdefault("feature_ctrl", {})[
                "enable_early_recv"
            ] = self.early_recv
        if self.cloud_tp is not None or self.cloud_dp is not None:
            if self.dynamic and self.dynamic.startswith("edge-"):
                raise ValueError("dynamic edges discover cloud parallelism at runtime")
            if not central and "deployment" not in cfg:
                raise ValueError("parallel shortcuts need an automatic topology")
            nodes = (
                [cfg["instances"]["cloud"].setdefault("args", {})]
                if central
                else cfg["deployment"]["clouds"]
            )
            for node in nodes:
                if self.cloud_dp is not None:
                    node["data-parallel-size" if central else "dp"] = self.cloud_dp
                    if self.cloud_tp is None:
                        node.pop("tensor-parallel-size" if central else "tp", None)
                if self.cloud_tp is not None:
                    node["tensor-parallel-size" if central else "tp"] = self.cloud_tp
        for expression in self.overrides:
            _override(cfg, expression, loader)
        if central and cfg.get("hosts"):
            cloud = cfg["instances"]["cloud"]
            args = cloud.setdefault("args", {})
            for key in ("tensor-parallel-size", "data-parallel-size"):
                if key in cfg["common"].get("args", {}):
                    args.setdefault(key, cfg["common"]["args"].pop(key))
            cloud_parallel(
                cloud,
                args,
                "tensor-parallel-size",
                "data-parallel-size",
                sizes=cfg.get("cloud_tp_sizes"),
            )


def cloud_parallel(
    cloud: dict,
    node: dict,
    tp: str = "tp",
    dp: str = "dp",
    *,
    sizes: list[int] | None = None,
) -> None:
    visible = cloud.get("env", {}).get("ASCEND_RT_VISIBLE_DEVICES")
    if visible == "@CLOUD_DEVICES":
        visible = cloud.get("defaults", {}).get("CLOUD_DEVICES")
    ids = [item.strip() for item in str(visible).split(",")]
    count = len(ids)
    if not all(item.isdecimal() for item in ids) or len(set(ids)) != count:
        raise ValueError("expected distinct numeric cloud device IDs")
    size = node.setdefault(dp, 1)
    if type(size) is not int or size < 1:
        raise ValueError("cloud DP must be a positive integer")
    if tp not in node:
        if count % size:
            raise ValueError(
                f"{count} devices cannot be split evenly across DP={size}; specify --cloud-tp"
            )
        node[tp] = count // size
        if sizes:
            node[tp] = max((n for n in sizes if n <= node[tp]), default=0)
    if sizes and node[tp] not in sizes:
        raise ValueError(f"cloud TP must be one of {sizes} for this model")
    if type(node[tp]) is not int or node[tp] < 1 or node[tp] * size > count:
        raise ValueError(f"cloud TP x DP must fit {count} visible devices")
