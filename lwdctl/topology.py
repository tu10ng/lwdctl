"""Compile static host deployments into matching launch arguments and DP endpoints."""

from itertools import pairwise
from typing import Any


def _positive(value: Any, key: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _keys(obj: Any, allowed: set[str], key: str) -> None:
    if not isinstance(obj, dict) or obj.keys() - allowed:
        raise ValueError(f"{key} expects a mapping with keys {sorted(allowed)}")


def _node(node: dict, spec: dict, common: dict) -> tuple[str, int]:
    role = spec["role"]
    group = role + "s"
    _keys(node, {"host", "tp", "dp"}, group)
    env = {**common.get("env", {}), **spec.get("env", {})}
    host = node.get("host", env.get("VLLM_HOST_IP"))
    if not isinstance(host, str) or not host.strip() or host.startswith(("@", "$")):
        raise ValueError(f"{role} needs a concrete host or VLLM_HOST_IP")
    spec.setdefault("env", {}).setdefault("VLLM_HOST_IP", host)
    tp = _positive(node.get("tp", 1), f"{role}.tp")
    dp = _positive(node.get("dp", 1), f"{role}.dp")
    if role == "edge" and dp != 1:
        raise ValueError("edge.dp must be 1; cloud.dp determines the logical DP count")
    args = spec.setdefault("args", {})
    managed = {
        "tensor-parallel-size",
        "data-parallel-size",
        "tp",
        "dp",
        "data-parallel-size-local",
        "dpl",
        "data-parallel-rank",
        "dpn",
        "data-parallel-start-rank",
        "data-parallel-external-lb",
    }
    for key in common.get("args", {}).keys() | args.keys():
        if key.replace("_", "-") in managed:
            raise ValueError(f"{role}: remove {key}; use deployment.tp/dp instead")
    args.update({"tensor-parallel-size": tp, "data-parallel-size": dp})
    devices = env.get("ASCEND_RT_VISIBLE_DEVICES")
    if devices is not None and not str(devices).startswith(("@", "$")):
        ids = [item.strip() for item in str(devices).split(",")]
        if not all(ids) or len(set(ids)) != len(ids) or len(ids) < tp * dp:
            raise ValueError(
                f"{role}: need at least {tp * dp} distinct visible devices"
            )
    return host, dp


def compile_host(cfg: dict, common: dict) -> None:
    plan = cfg["deployment"]
    _keys(
        plan,
        {
            "scene",
            "data_plane_comm",
            "edges",
            "clouds",
            "links",
            "ctrl_port",
            "data_port",
            "coord_port",
            "feature_ctrl",
            "qos",
            "data_plane_host",
            "observability",
            "control_plane",
        },
        "deployment",
    )
    if plan.get("data_plane_comm", "host") != "host":
        raise ValueError("only static host communication is supported")
    scene = plan.get("scene", "lwd_cluster")
    if scene not in ("lwd_cluster", "edge_share"):
        raise ValueError("expected lwd_cluster or edge_share")
    edges, clouds = len(plan["edges"]), len(plan["clouds"])
    multi = edges > 1 or clouds > 1
    if multi and scene != "lwd_cluster":
        raise ValueError("multiple independent hosts require scene=lwd_cluster")
    links = [{"edge": e, "cloud": c} for e in range(edges) for c in range(clouds)]
    if plan.get("links", links) != links:
        raise ValueError("expected full-mesh links in edge/cloud order")
    layout = {
        "deployment": {
            "mode": 0,
            "scene": scene,
            "edges_num": edges,
            "clouds_num": clouds,
            "data_plane_comm": "host",
            "data_plane_host": plan.get(
                "data_plane_host", {"deployment": "in_process"}
            ),
        },
        "feature_ctrl": plan.get("feature_ctrl", {}),
        "instance_links": links,
    }
    for key in ("qos", "observability", "control_plane"):
        if key in plan:
            layout[key] = plan[key]
    cfg["layout"] = layout
    count = _positive(plan["clouds"][0].get("dp", 1), "cloud.dp")
    ctrl = _positive(plan.get("ctrl_port", 5558), "ctrl_port")
    data = _positive(plan.get("data_port", ctrl + max(count, 2)), "data_port")
    bases = {"ctrl_port": ctrl, "data_port": data}
    if multi:
        bases["coord_port"] = _positive(
            plan.get("coord_port", max(ctrl, data) + count), "coord_port"
        )
    elif "coord_port" in plan:
        raise ValueError("coord_port is only used for multi-instance clusters")
    starts = sorted(bases.values())
    if starts[-1] + count - 1 > 65535 or any(
        b - a < count for a, b in pairwise(starts)
    ):
        raise ValueError("cloud listener ranges overlap or exceed 65535")
    layout.update(edges=[], clouds=[])
    addresses = set()
    for spec in cfg["instances"].values():
        role = spec["role"]
        group = role + "s"
        index = len(layout[group])
        spec["instance_id"] = index
        addr, dp = _node(plan[group][index], spec, common)
        if multi and addr in addresses:
            raise ValueError(f"expected distinct transport hosts, got {addr} twice")
        addresses.add(addr)
        if role == "cloud" and dp != count:
            raise ValueError("all clouds must have the same DP count")
        # Edge launches once but has one logical endpoint per cloud DP index.
        endpoints = []
        for idx in range(count):
            endpoint = {"dp_idx": idx, "addr": addr}
            if role == "cloud":
                endpoint.update({key: base + idx for key, base in bases.items()})
            endpoints.append(endpoint)
        instance = {"id": index, "dp": endpoints}
        if multi:
            instance["coordination"] = {"enabled": True}
            if role == "edge":
                instance["coordination"]["placement_only"] = True
        layout[group].append(instance)


def check_host(layout: dict, instances: dict, common: dict) -> None:
    cloud = layout["clouds"][0]["dp"]
    ports = {
        row[key]
        for row in cloud
        for key in ("ctrl_port", "data_port", "coord_port")
        if key in row
    }
    for spec in instances.values():
        role = spec["role"]
        args = {
            k.replace("_", "-"): v
            for src in (common, spec)
            for k, v in src.get("args", {}).items()
        }
        expected = 1 if role == "edge" else len(cloud)
        launch = args.get("data-parallel-size", args.get("dp", 1))
        if _positive(launch, "data-parallel-size") != expected:
            raise ValueError(f"{role} requires data-parallel-size={expected}")
        if args.get("pipeline-parallel-size", 1) != 1:
            raise ValueError("LWD requires pipeline-parallel-size=1")
        if role == "cloud":
            for key in ("port", "master-port", "data-parallel-rpc-port"):
                value = args.get(key)
                if isinstance(value, str) and value.startswith("@"):
                    value = spec.get("defaults", {}).get(value[1:])
                if value in ports:
                    raise ValueError(f"cloud {key} conflicts with a topology listener")
