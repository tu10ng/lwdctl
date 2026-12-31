"""LWD launch bundle generator."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from lwdctl.choices import Choices, add_options, host_files, select_devices
from lwdctl.environment import local_machine, resolve_local, unique
from lwdctl.generate import launch, render
from lwdctl.probe import probe
from lwdctl.probe.software import probe_repos
from lwdctl.recipes import dsv4, dsv41, glm53, qwen36
from lwdctl.recipes.common import deployment, ucx
from lwdctl.topology import check_launch, compile_members, compile_topology
from lwdctl.versions import TARGETS, adapt_layout, manifest_for

MODELS = {"dsv4": dsv4, "dsv41": dsv41, "glm53": glm53, "qwen36": qwen36}


def unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in mapping:
            raise ValueError(f"duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


class UniqueSafeLoader(yaml.SafeLoader):
    pass


UniqueSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping
)


def load(path: Path) -> dict:
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueSafeLoader)
    if not isinstance(data, dict) or "extends" in data:
        raise ValueError(f"expected a standalone machine mapping: {path}")
    return data


def _machine(model, machine: dict, name: str, role: str, choices: Choices) -> dict:
    if not {"host", "nic", "devices"} <= machine.keys():
        raise ValueError(
            f"{name}: inventory requires host, nic and devices at the top level"
        )
    central = choices.mode == "centralized"
    dynamic = choices.link in ("instance", "request")
    device = choices.data_plane == "device"
    nic, host = machine["nic"], machine["host"]
    network = {}
    if not central and getattr(model, "MANAGEMENT", False):
        network = machine.get("launch_networks", {}).get("management", {})
    management = machine.get("management_ip") or network.get("env", {}).get(
        "VLLM_HOST_IP", host
    )
    recipe = model.recipe(central, nic, management)
    common = recipe["common"]
    mapped = machine.get("model_paths", {}).get(common.get("model"), {}).get(role)
    if not central and mapped:
        common["model"] = mapped
    base = {k: machine[k] for k in ("env", "args", "prepend") if k in machine}
    base.setdefault("env", {})["VLLM_HOST_IP"] = host
    if machine.get("hccl_nic"):
        base["env"]["HCCL_SOCKET_IFNAME"] = nic
    if not central and machine.get("lwd_tp_nic"):
        base["env"]["TP_SOCKET_IFNAME"] = nic
    devices = machine["devices"]
    extra = network.get("ucx", {})
    if dynamic:
        devices = machine.get("dynamic_devices", devices)
        network = {"env": {"HCCL_IF_IP": management, "MASTER_ADDR": management}}
        extra = machine.get("dynamic_ucx", extra)
    transport = (
        {} if central or device else launch(ucx(), machine.get("ucx", {}), extra)
    )
    spec = launch(
        {"role": role, "host": host, "devices": devices, "tp": 1, "dp": 1},
        common,
        base,
        transport,
        {"env": network.get("env", {})},
        recipe[role],
    )
    if dynamic:
        spec.update(member_name=name, management_ip=management)
    if choices.role:
        spec.update(devices=None, recipe_model=spec["model"])
    if device and spec["env"].get("GLOO_SOCKET_IFNAME") == "lo":
        spec["env"]["GLOO_SOCKET_IFNAME"] = nic
    return spec


def prepare(
    model, choices: Choices, machine=None, snapshot=None, host_dir=None
) -> dict:
    central = choices.mode == "centralized"
    if choices.dynamic and (central or choices.hosts is not None):
        raise ValueError("--dynamic requires LWD and replaces --hosts")
    hosts = choices.dynamic or choices.hosts
    if choices.role:
        hosts = f"{choices.role}-{machine['host']}"
        name = choices.name or hosts
        groups = {choices.role: [_machine(model, machine, name, choices.role, choices)]}
    else:
        files = host_files(hosts, central, bool(choices.dynamic), host_dir)
        groups = {
            role: [
                _machine(model, load(path), path.stem, role, choices) for path in paths
            ]
            for role, paths in files.items()
        }
    device = choices.data_plane == "device"
    if central and (choices.scene or choices.data_plane):
        raise ValueError("--scene and --data-plane are LWD-only")
    if choices.link and (central or choices.dynamic or device):
        raise ValueError("--link requires UCX and --hosts")
    if not (
        central
        or choices.dynamic
        or device
        or choices.link
        or choices.scene == "edge_share"
    ):
        raise ValueError(
            "select --link instance or --link request (legacy: --link static)"
        )
    plan = None if central else deployment()
    if plan is not None:
        if choices.scene:
            plan["scene"] = choices.scene
        if choices.data_plane:
            plan["data_plane_comm"] = choices.data_plane
    choices.apply(groups, plan, UniqueSafeLoader)
    if choices.role:
        spec = groups[choices.role][0]
        if spec["host"] != machine["host"]:
            raise ValueError("use --transport-ip to select a local address")
        resolve_local(spec, snapshot)
    instances = {}
    cfg = {"hosts": hosts, "instances": instances}
    if central:
        cfg["mode"] = "centralized"
    else:
        cfg["deployment"] = plan
    if choices.link in ("instance", "request"):
        cfg["link"] = choices.link
    for role, group in groups.items():
        for index, spec in enumerate(group):
            select_devices(spec)
            node = {key: spec.pop(key) for key in ("host", "tp", "dp")}
            args, env = spec["args"], spec["env"]
            if not env.get("VLLM_HOST_IP"):
                raise ValueError("VLLM_HOST_IP is required")
            if central:
                args.update(
                    {
                        "tensor-parallel-size": node["tp"],
                        "data-parallel-size": node["dp"],
                    }
                )
            else:
                plan.setdefault(role + "s", []).append(node)
                if cfg.get("link") and env.get("VLLM_HOST_IP") != node["host"]:
                    raise ValueError("dynamic VLLM_HOST_IP must match transport host")
                if not device:
                    master = (
                        instances["edge"]
                        if role == "cloud" and "edge" in instances and len(group) == 1
                        else spec
                    )
                    args.setdefault(
                        "master-addr",
                        master.get("management_ip", master["env"]["VLLM_HOST_IP"]),
                    )
                    if "MASTER_ADDR" in env:
                        env["MASTER_ADDR"] = args["master-addr"]
            instances[role if len(group) == 1 else f"{role}_{index}"] = spec
    if cfg.get("link"):
        compile_members(cfg, choices.link, choices.gateway)
    elif not central:
        compile_topology(cfg, dynamic=bool(choices.dynamic))
    for name, spec in instances.items():
        if spec["role"] == "cloud" and hasattr(model, "configure_cloud"):
            model.configure_cloud(spec["args"])
        if not spec.get("model"):
            raise ValueError(f"missing model for {name}")
        args = {
            k.replace("_", "-"): v
            for k, v in spec.get("args", {}).items()
            if v is not None
        }
        if "port" in args and (
            type(args["port"]) is not int or not 1 <= args["port"] <= 65535
        ):
            raise ValueError("expected port in 1..65535")
        loader = args.get("model-loader-extra-config", {})
        if not isinstance(loader, dict):
            raise yaml.YAMLError("model-loader-extra-config must be a mapping")
        if loader.get("enable_multithread_load") and args.get(
            "safetensors-load-strategy"
        ) not in (None, "lazy"):
            raise ValueError(
                "enable_multithread_load requires lazy safetensors loading"
            )
        if args.get("enable-auto-tool-choice") and not args.get("tool-call-parser"):
            raise ValueError("enable-auto-tool-choice requires tool-call-parser")
        if spec["role"] == "edge" and "speculative-config" in args:
            raise ValueError("edge must not set speculative-config")
        if "lwd_config" in args.get("additional-config", {}):
            raise ValueError("lwd_config is managed by lwdctl")
    if "layout" in cfg:
        check_launch(cfg["layout"], instances)
    return cfg


def _resolve_bundle(
    recipe: str,
    choices: Choices,
    args,
    **versions: Any,
) -> tuple[dict, dict]:
    machine = snapshot = None
    if choices.role:
        if (
            choices.mode == "centralized"
            or choices.link not in ("instance", "request")
            or choices.data_plane == "device"
            or args.host_dir
        ):
            raise ValueError("--role requires --link instance/request and no inventory")
        snapshot = probe()
        machine = local_machine(snapshot, args)
    elif any(
        v is not None
        for v in (
            args.transport_ip,
            args.management_ip,
            args.rdma,
            args.ucx_lib,
            args.jemalloc,
        )
    ):
        raise ValueError("local probe selectors require --role")
    cfg = prepare(
        MODELS[recipe.removesuffix("-central")],
        choices,
        machine,
        snapshot,
        args.host_dir,
    )
    repos = snapshot["software"]["repos"] if snapshot else probe_repos()
    for key, flag in [("vllm", "vllm"), ("vllm-ascend", "ascend")]:
        path = getattr(args, flag + "_repo")
        if not path:
            path = Path(unique(repos.get(key, []), f"--{flag}-repo"))
        versions[flag + "_repo"] = path
    manifest = manifest_for(cfg, recipe, remote=args.remote, **versions)
    if snapshot:
        manifest["probe"] = snapshot
        manifest["member"] = cfg["layouts"][choices.role]["name"]
    manifest.update(hosts=cfg["hosts"], mode=cfg.get("mode", "lwd"))
    if "cloud" in cfg["instances"]:
        args = cfg["instances"]["cloud"]["args"]
        manifest.update(
            cloud_tp=args["tensor-parallel-size"],
            cloud_dp=args["data-parallel-size"],
        )
    if "layout" in cfg:
        manifest["data_plane_comm"] = cfg["layout"]["deployment"]["data_plane_comm"]
    if choices.dynamic:
        manifest["member"] = cfg["layout"]["name"]
    if "layouts" in cfg:
        manifest.update(link=cfg["link"], data_plane_comm="host")
        cfg["layouts"] = {
            name: adapt_layout(layout, manifest["capabilities"])
            for name, layout in cfg["layouts"].items()
        }
    if len(cfg["instances"]) > 2:
        manifest["instances"] = {
            name: {
                "role": spec["role"],
                "id": cfg["layouts"][name]["name"]
                if "layouts" in cfg
                else spec["instance_id"],
                "host": spec["env"]["VLLM_HOST_IP"],
                "tp": spec["args"]["tensor-parallel-size"],
                "dp": spec["args"]["data-parallel-size"],
            }
            for name, spec in cfg["instances"].items()
        }
    if cfg.get("layout"):
        cfg["layout"] = adapt_layout(cfg["layout"], manifest["capabilities"])
    return cfg, manifest


def main() -> int:
    p = argparse.ArgumentParser(prog="lwdctl")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe", help="print live container facts as JSON")
    for cmd in ("validate", "generate", "inspect"):
        x = sub.add_parser(cmd)
        x.add_argument("recipe", help="model: " + ", ".join(MODELS))
        x.add_argument(
            "-o",
            "--output",
            help="exact bundle directory (default: timestamped run under dist/)",
        )
        x.add_argument(
            "--host-dir", type=Path, help="alternative inventory for --hosts/--dynamic"
        )
        x.add_argument("--remote", help="override Git remote for main/v032")
        x.add_argument(
            "--target",
            choices=TARGETS,
            required=True,
            help="local reads working trees; main/v032 read remote-tracking refs",
        )
        x.add_argument("--vllm-ref", help="vllm branch, tag or commit")
        x.add_argument("--ascend-ref", help="vllm-ascend branch, tag or commit")
        x.add_argument(
            "--vllm-repo", type=Path, help="local repo (default: sibling vllm checkout)"
        )
        x.add_argument(
            "--ascend-repo",
            type=Path,
            help="local repo (default: sibling vllm-ascend checkout)",
        )
        add_options(x)
    args = p.parse_args()
    try:
        if args.cmd == "probe":
            print(json.dumps(probe(), indent=2, ensure_ascii=False))
            return 0
        recipe = args.recipe.removesuffix("-central")
        if recipe not in MODELS:
            raise ValueError(
                "use a model name, not a recipe path: " + ", ".join(MODELS)
            )
        if not args.mode and args.recipe.endswith("-central"):
            args.mode = "centralized"
        if args.mode == "centralized":
            recipe += "-central"
        choices = Choices(
            args.edge_device,
            args.cloud_devices,
            args.mode,
            args.hosts,
            args.cloud_tp,
            args.cloud_dp,
            args.early_recv,
            tuple(args.overrides),
            max_model_len=args.max_model_len,
            apc=args.apc,
            scene=args.scene,
            data_plane=args.data_plane,
            dynamic=args.dynamic,
            role=args.role,
            link=args.link,
            gateway=args.gateway,
            name=args.name,
            cloud_cidrs=tuple(args.cloud_cidr or ()),
        )
        cfg, manifest = _resolve_bundle(
            recipe,
            choices,
            args,
            target=args.target,
            vllm_ref=args.vllm_ref,
            ascend_ref=args.ascend_ref,
        )
        if args.cmd == "validate":
            result = {"valid": True, "instances": list(cfg["instances"])}
            if manifest["sources"]:
                result["manifest"] = manifest
            print(json.dumps(result))
        elif args.cmd == "inspect":
            if manifest["sources"]:
                cfg = {"manifest": manifest, "config": cfg}
            print(yaml.safe_dump(cfg, sort_keys=False))
        else:
            out = Path(args.output or "dist")
            if args.output is None:
                out = out / recipe / manifest["hosts"] / manifest["target"]
            if (
                args.output is None
                and cfg.get("layout", {}).get("deployment", {}).get("scene")
                == "edge_share"
            ):
                out /= "edge_share"
            if (
                args.output is None
                and cfg.get("layout", {}).get("deployment", {}).get("data_plane_comm")
                == "device"
            ):
                out /= "device"
            if args.output is None and cfg.get("link"):
                out /= cfg["link"]
            if args.output is None:
                out /= datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                out.mkdir(parents=True, exist_ok=False)
            files = render(cfg, out, manifest)
            print(
                json.dumps({"generated": [str(x) for x in files]}, ensure_ascii=False)
            )
        return 0
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        print(f"lwdctl: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
