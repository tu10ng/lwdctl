"""Compile LWD deployments into matching launch arguments and DP endpoints."""

import re
from copy import deepcopy
from ipaddress import ip_address, ip_network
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


def _share_edge(cfg: dict, count: int) -> None:
    """One physical engine, one HTTP frontend per cloud."""
    plan, layout = cfg["deployment"], cfg["layout"]
    primary = layout["edges"][0]
    template = cfg["instances"].pop("edge")
    args = template["args"]
    port = args.get("port", 8000)
    if isinstance(port, str) and port.startswith("@"):
        port = template.get("defaults", {}).get(port[1:])
    port = _positive(port, "edge HTTP port")
    rpc = _positive(plan.get("rpc_port", 8100), "rpc_port")
    base = _positive(plan.get("api_bind_base_port", 61000), "api_bind_base_port")
    if count > 8 or max(port + count - 1, rpc, base + 15) > 65535:
        raise ValueError("edge_share supports up to eight frontends and ports <= 65535")
    reserved = [*range(port, port + count), rpc, *range(base, base + 16)]
    if len(set(reserved)) != len(reserved) or any(
        args.get(key) in reserved for key in ("master-port", "data-parallel-rpc-port")
    ):
        raise ValueError("edge_share HTTP, RPC, engine IO or launch ports conflict")
    host = ip_address(primary["dp"][0]["addr"])
    endpoint = f"[{host}]:{rpc}" if host.version == 6 else f"{host}:{rpc}"
    layout["deployment"]["api_bind_base_port"] = base
    layout["edges"] = []
    for index in range(count):
        edge = deepcopy(primary)
        edge["id"] = index
        edge["api"] = {"attach" if index else "rpc_port": endpoint}
        layout["edges"].append(edge)
        spec = deepcopy(template)
        spec["instance_id"] = index
        spec["args"].pop("api_server_count", None)
        spec["args"].update({"port": port + index, "api-server-count": count})
        if "API_PORT" in spec.get("defaults", {}):
            spec["defaults"]["API_PORT"] = port + index
        cfg["instances"][f"edge_{index}"] = spec


def _listeners(
    plan: dict,
    count: int,
    *,
    coordinated: bool,
    dynamic: bool = False,
    device: bool = False,
) -> dict:
    ctrl = _positive(plan.get("ctrl_port", 5558), "ctrl_port")
    bases = {"ctrl_port": ctrl}
    if not device:
        bases["data_port"] = _positive(
            plan.get("data_port", ctrl + max(count, 2)), "data_port"
        )
    if coordinated:
        bases["coord_port"] = _positive(
            plan.get("coord_port", 18000 if dynamic else max(bases.values()) + count),
            "coord_port",
        )
    elif "coord_port" in plan:
        raise ValueError("coord_port requires an enabled coordination listener")
    starts = sorted(bases.values())
    if starts[-1] + count - 1 > 65535 or any(
        b - a < count for a, b in pairwise(starts)
    ):
        raise ValueError("cloud listener ranges overlap or exceed 65535")
    return bases


def compile_members(cfg: dict, common: dict, link: str, gateway_urls: dict) -> None:
    plan = cfg["deployment"]
    if plan.get("scene", "lwd_cluster") != "lwd_cluster":
        raise ValueError("--link instance/request requires lwd_cluster")
    if {"discovery", "name"}.intersection(plan):
        raise ValueError("--link derives discovery and member names from --hosts")
    port_keys = {"ctrl_port", "data_port", "coord_port"}
    if link == "request" and port_keys.intersection(plan):
        raise ValueError("request mode derives DP ports at runtime")
    settings = {
        k: v for k, v in plan.items() if k not in {"edges", "clouds"} | port_keys
    }
    clouds = plan["clouds"]
    layouts = cfg["layouts"] = {}
    offsets = {"edge": 0, "cloud": 0}
    for name, spec in cfg["instances"].items():
        role = spec["role"]
        group = role + "s"
        index = offsets[role]
        offsets[role] += 1
        node = plan[group][index]
        local = {**settings, group: [node], "name": spec.pop("member_name")}
        management = spec.pop("management_ip")
        if link == "instance":
            if role == "edge":
                local["discovery"] = {
                    "cloud_cidrs": [str(ip_network(c["host"])) for c in clouds],
                    "coord_ports": [plan.get("coord_port", 18000)],
                }
            else:
                local.update({k: plan[k] for k in port_keys if k in plan})
        member = {"deployment": local, "instances": {role: spec}}
        compile_topology(member, common, dynamic=True, request=link == "request")
        layout = layouts[name] = member["layout"]
        if link == "request":
            layout["gateway"] = {"enabled": True}
            if role == "edge":
                model = spec["args"].get("served-model-name")
                if model not in gateway_urls:
                    raise ValueError(
                        f"configure gateway_urls[{model!r}] in env.yaml for --link request"
                    )
                layout["gateway"]["url"] = gateway_urls[model]
            else:
                layout["coordination"]["listen_host"] = management
        check_launch(layout, member["instances"], common, count=node.get("dp", 1))


def _dynamic(cfg: dict, common: dict, layout: dict, request: bool) -> None:
    plan = cfg["deployment"]
    (spec,) = cfg["instances"].values()
    role = spec["role"]
    edge = role == "edge"
    if (
        layout["deployment"]["data_plane_host"].get("deployment", "in_process")
        != "in_process"
    ):
        raise ValueError("dynamic membership requires host in_process")
    if not isinstance(plan.get("name"), str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", plan["name"]
    ):
        raise ValueError("invalid dynamic member name")
    addr, count = _node(plan[role + "s"][0], spec, common)
    layout["deployment"]["dynamic_membership"] = True
    layout["name"] = plan["name"]
    layout["coordination"] = {"enabled": True}
    if edge:
        layout["coordination"]["placement_only"] = True
    if request:
        return
    if edge:
        discovery = plan.get("discovery", {})
        _keys(discovery, {"cloud_cidrs", "coord_ports"}, "discovery")
        cidrs = discovery.get("cloud_cidrs")
        if (
            not isinstance(cidrs, list)
            or not cidrs
            or not all(isinstance(c, str) for c in cidrs)
        ):
            raise ValueError(
                "dynamic edge requires --cloud-cidr or deployment.discovery.cloud_cidrs"
            )
        if sum(ip_network(c).num_addresses for c in cidrs) > 1024:
            raise ValueError("use at most 1024 candidate cloud addresses")
        ports = discovery.get("coord_ports", [18000])
        if (
            not isinstance(ports, list)
            or not 1 <= len(ports) <= 16
            or any(_positive(port, "coord_ports") > 65535 for port in ports)
            or len(set(ports)) != len(ports)
        ):
            raise ValueError("expected 1-16 distinct discovery ports in 1..65535")
        layout["discovery"] = {"cloud_cidrs": cidrs, "coord_ports": ports}
        bases = {}
    else:
        layout["coordination"]["listen_host"] = addr
        bases = _listeners(plan, count, coordinated=True, dynamic=True)
    layout["dp"] = _endpoints(addr, count, bases)


def _endpoints(addr: str, count: int, bases: dict) -> list[dict]:
    return [
        {
            "dp_idx": idx,
            "addr": addr,
            **{key: base + idx for key, base in bases.items()},
        }
        for idx in range(count)
    ]


def compile_topology(
    cfg: dict, common: dict, *, dynamic: bool = False, request: bool = False
) -> None:
    plan = cfg["deployment"]
    keys = {
        "scene",
        "data_plane_comm",
        "feature_ctrl",
        "qos",
        "data_plane_host",
        "observability",
        "control_plane",
    }
    if dynamic:
        keys.update(
            {"name", "edges", "discovery"}
            if "edge" in cfg["instances"]
            else {"name", "clouds"}
        )
    else:
        keys.update({"edges", "clouds", "links", "rpc_port", "api_bind_base_port"})
    if "cloud" in cfg["instances"] or not dynamic:
        keys.update({"ctrl_port", "data_port", "coord_port"})
    _keys(plan, keys, "deployment")
    comm = plan.get("data_plane_comm", "host")
    if comm not in ("host", "device"):
        raise ValueError("expected host or device data plane")
    device = comm == "device"
    if device and dynamic:
        raise ValueError("dynamic membership requires host in_process")
    if device and "data_port" in plan:
        raise ValueError("deployment.data_port is host-only")
    scene = plan.get("scene", "lwd_cluster")
    if scene not in ("lwd_cluster", "edge_share"):
        raise ValueError("expected lwd_cluster or edge_share")
    layout = {
        "deployment": {
            "scene": scene,
            "data_plane_comm": comm,
        },
        "feature_ctrl": plan.get("feature_ctrl", {}),
    }
    if not device:
        layout["deployment"]["data_plane_host"] = plan.get(
            "data_plane_host", {"deployment": "in_process"}
        )
        if "qos" in plan:
            layout["qos"] = plan["qos"]
    for key in ("observability", "control_plane"):
        if key in plan:
            layout[key] = plan[key]
    cfg["layout"] = layout
    if dynamic:
        _dynamic(cfg, common, layout, request)
        return
    edges, clouds = len(plan["edges"]), len(plan["clouds"])
    multi = edges > 1 or clouds > 1
    shared = multi and scene == "edge_share"
    if shared and edges != 1:
        raise ValueError("edge_share needs one physical edge and one or more clouds")
    if not shared and {"rpc_port", "api_bind_base_port"}.intersection(plan):
        raise ValueError("frontend ports require multi-cloud edge_share")
    if shared:
        edges = clouds
        links = [{"edge": i, "cloud": i} for i in range(clouds)]
    else:
        links = [{"edge": e, "cloud": c} for e in range(edges) for c in range(clouds)]
    if plan.get("links", links) != links:
        raise ValueError("links do not match the generated scene")
    layout["deployment"].update(mode=0, edges_num=edges, clouds_num=clouds)
    layout["instance_links"] = links
    count = _positive(plan["clouds"][0].get("dp", 1), "cloud.dp")
    coordinated = (multi and not shared) or (scene == "edge_share" and not device)
    bases = _listeners(plan, count, coordinated=coordinated, device=device)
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
        endpoints = _endpoints(addr, count, bases if role == "cloud" else {})
        instance = {"id": index, "dp": endpoints}
        if coordinated and (role == "cloud" or scene == "lwd_cluster"):
            instance["coordination"] = {"enabled": True}
            if role == "edge":
                instance["coordination"]["placement_only"] = True
        layout[group].append(instance)
    if device:
        _device_world(cfg)
    if shared:
        _share_edge(cfg, clouds)


def _device_world(cfg: dict) -> None:
    """Assign physical ranks before duplicating any attach-only frontends."""
    layout = cfg["layout"]
    cursor = 0
    master = None
    for spec in cfg["instances"].values():
        role = spec["role"]
        rows = layout[role + "s"][spec["instance_id"]]["dp"]
        args, env = spec["args"], spec["env"]
        if any(
            args.get(k, 1) != 1
            for k in (
                "prefill-context-parallel-size",
                "prefill_context_parallel_size",
                "pcp",
            )
        ):
            raise ValueError("device rank generation currently requires PCP=1")
        tp = args["tensor-parallel-size"]
        for row in rows:
            row["ranks"] = list(range(cursor, cursor + tp))
            if role == "cloud":
                cursor += tp
        if role == "edge":
            cursor += tp
        if master is None:
            master = (
                args.get("master-addr", env["VLLM_HOST_IP"]),
                args.get("master-port", 29500),
            )
        addr, port = master
        if (
            args.setdefault("master-addr", addr) != addr
            or args.setdefault("master-port", port) != port
        ):
            raise ValueError("device instances must share master-addr and master-port")
        env.update(MASTER_ADDR=addr, MASTER_PORT=port)
        if env.get("GLOO_SOCKET_IFNAME") == "lo":
            env["GLOO_SOCKET_IFNAME"] = "@NIC_NAME"
    layout["deployment"]["hccl_world_size"] = cursor


def check_launch(
    layout: dict, instances: dict, common: dict, *, count: int | None = None
) -> None:
    cloud = layout["clouds"][0]["dp"] if "clouds" in layout else layout.get("dp", [])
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
        expected = 1 if role == "edge" else (count or len(cloud))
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
