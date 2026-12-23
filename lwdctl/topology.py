"""Compile one static host pair into matching launch arguments and DP endpoints."""

from typing import Any


def _positive(value: Any, key: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _keys(obj: Any, allowed: set[str], key: str) -> None:
    if not isinstance(obj, dict) or obj.keys() - allowed:
        raise ValueError(f"{key} expects a mapping with keys {sorted(allowed)}")


def _node(plan: dict, instances: dict, common: dict, role: str) -> tuple[str, int]:
    group = role + "s"
    nodes = plan.get(group)
    specs = [s for s in instances.values() if s.get("role") == role]
    if not isinstance(nodes, list) or len(nodes) != 1 or len(specs) != 1:
        raise ValueError(f"expected one deployment.{group} entry and one {role} script")
    node, spec = nodes[0], specs[0]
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
    links = [{"edge": 0, "cloud": 0}]
    if plan.get("links", links) != links:
        raise ValueError("expected edge 0 -> cloud 0")
    layout = {
        "deployment": {
            "mode": 0,
            "scene": scene,
            "edges_num": 1,
            "clouds_num": 1,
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
    instances = cfg.setdefault("instances", {})
    for role in ("edge", "cloud"):
        if not any(spec.get("role") == role for spec in instances.values()):
            instances.setdefault(role, {"role": role})
    if len(instances) != 2:
        raise ValueError("automatic deployment needs one edge and one cloud script")
    # The edge launches once, but has one logical endpoint per cloud DP.
    edge_addr, _ = _node(plan, instances, common, "edge")
    cloud_addr, count = _node(plan, instances, common, "cloud")
    addresses = {"edge": edge_addr, "cloud": cloud_addr}
    ctrl = _positive(plan.get("ctrl_port", 5558), "ctrl_port")
    data = _positive(plan.get("data_port", ctrl + max(count, 2)), "data_port")
    if max(ctrl, data) + count - 1 > 65535 or abs(ctrl - data) < count:
        raise ValueError("cloud ctrl/data port ranges overlap or exceed 65535")
    for role, addr in addresses.items():
        endpoints = []
        for idx in range(count):
            endpoint = {"dp_idx": idx, "addr": addr}
            if role == "cloud":
                endpoint.update(ctrl_port=ctrl + idx, data_port=data + idx)
            endpoints.append(endpoint)
        layout[role + "s"] = [{"id": 0, "dp": endpoints}]


def check_host_pair(layout: dict, instances: dict, common: dict) -> None:
    cloud = layout["clouds"][0]["dp"]
    ports = {row[key] for row in cloud for key in ("ctrl_port", "data_port")}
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
                if args.get(key) in ports:
                    raise ValueError(f"cloud {key} conflicts with a topology listener")
