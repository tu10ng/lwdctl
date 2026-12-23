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
        },
        "deployment",
    )
    layout = cfg.setdefault("layout", {})
    if cfg.get("mode", "lwd") != "lwd" or "edges" in layout or "clouds" in layout:
        raise ValueError(
            "deployment requires lwd mode without manual layout.edges/clouds"
        )
    dep = layout.setdefault("deployment", {})
    if (
        plan.get("data_plane_comm", "host") != "host"
        or dep.get("data_plane_comm", "host") != "host"
        or dep.get("dynamic_membership")
        or "hccl_world_size" in dep
    ):
        raise ValueError("automatic deployment supports only static host communication")
    dep.setdefault("mode", 0)
    dep["scene"] = plan.get("scene", dep.get("scene", "lwd_cluster"))
    dep["data_plane_comm"] = "host"
    dep.setdefault("data_plane_host", {"deployment": "in_process"})
    layout.setdefault("feature_ctrl", {})
    links = [{"edge": 0, "cloud": 0}]
    if (
        plan.get("links", links) != links
        or layout.get("instance_links", links) != links
    ):
        raise ValueError("automatic deployment requires exactly edge 0 -> cloud 0")
    layout["instance_links"] = links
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
    for group in ("edges", "clouds"):
        dep.setdefault(group + "_num", 1)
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
    if layout["deployment"].get("data_plane_comm") != "host" or any(
        len(layout[group]) != 1 for group in ("edges", "clouds")
    ):
        return
    if sorted(spec["role"] for spec in instances.values()) != ["cloud", "edge"]:
        raise ValueError("a host pair needs one edge and one cloud script")
    pair = {role: layout[role + "s"][0].get("id") for role in ("edge", "cloud")}
    if any(type(i) is not int or i < 0 for i in pair.values()):
        raise ValueError("host instance IDs must be nonnegative integers")
    if layout["deployment"]["scene"] == "edge_share" and any(pair.values()):
        raise ValueError("single-pair edge_share requires edge and cloud id 0")
    if layout.get("instance_links", [pair]) != [pair]:
        raise ValueError(f"expected instance_links: {[pair]}")
    cloud = layout["clouds"][0].get("dp", [])
    edge = layout["edges"][0].get("dp", [])
    if not cloud or len(edge) != len(cloud):
        raise ValueError("host edge/cloud topology DP counts must match and be nonzero")
    listeners = set()
    for role, rows in (("edge", edge), ("cloud", cloud)):
        if sorted(_positive_index(row.get("dp_idx")) for row in rows) != list(
            range(len(cloud))
        ):
            raise ValueError(f"{role} dp_idx must be contiguous from 0")
        for row in rows:
            if not row.get("addr") or row.get("ranks"):
                raise ValueError("host DP needs an address and no ranks")
            for key in ("ctrl_port", "data_port"):
                if role == "edge":
                    if row.get(key) is not None:
                        raise ValueError(f"{key} is cloud-only")
                    continue
                port = _positive(row.get(key), key)
                listener = (row["addr"], port)
                if port > 65535 or listener in listeners:
                    raise ValueError(f"invalid or duplicate cloud listener {listener}")
                listeners.add(listener)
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
                if any(args.get(key) == port for _, port in listeners):
                    raise ValueError(f"cloud {key} conflicts with a topology listener")


def _positive_index(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("dp_idx must be a nonnegative integer")
    return value
