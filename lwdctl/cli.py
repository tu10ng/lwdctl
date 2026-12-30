"""LWD launch bundle generator."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from lwdctl.choices import Choices, add_options, cloud_parallel, host_files
from lwdctl.environment import Environment
from lwdctl.generate import launch, render
from lwdctl.recipes import dsv4, dsv41, glm53, qwen36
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


def _expand_hosts(cfg: dict, files: dict, common: dict) -> None:
    templates = cfg["instances"]
    plan = cfg["deployment"]
    if set(templates) != {"edge", "cloud"}:
        raise ValueError("expected edge and cloud role templates")
    network = cfg.pop("launch_network", None)
    device = plan.get("data_plane_comm") == "device"
    instances = {}
    for role, paths in files.items():
        template = templates[role]
        nodes = plan.get(role + "s")
        if not isinstance(nodes, list) or not nodes or len(nodes) != len(paths):
            raise ValueError(f"deployment.{role}s must match the selected hosts")
        for index, node in enumerate(nodes):
            if not isinstance(node, dict):
                raise TypeError(f"expected a mapping for {role} {index}")
            spec = {"role": role}
            machine = load(paths[index])
            base = machine["instances"][role]
            node.setdefault("host", base["env"]["VLLM_HOST_IP"])
            network_settings = dict(machine.get("launch_networks", {}).get(network, {}))
            network_ucx = network_settings.pop("ucx", {})
            if cfg.get("link"):
                management = network_settings.get("env", {}).get(
                    "VLLM_HOST_IP", node["host"]
                )
                spec.update(member_name=paths[index].stem, management_ip=management)
                network_settings = {
                    "env": {"HCCL_IF_IP": management, "MASTER_ADDR": management}
                }
                network_ucx = machine.get("dynamic_ucx", network_ucx)
            if not device:
                base = launch(base, machine.get("ucx", {}), network_ucx)
            spec = launch(
                spec,
                machine.get("common", {}),
                common,
                base,
                machine.get("lwd", {}),
                network_settings,
            )
            path = machine.get("model_paths", {}).get(common.get("model"), {}).get(role)
            if path:
                spec["model"] = path
            override = node.pop("launch", {})
            if (
                not isinstance(override, dict)
                or "role" in override
                or spec.get("role") != role
            ):
                raise ValueError(f"invalid launch template for {role} {index}")
            spec = deepcopy(launch(common, spec, template, override))
            if not device:
                master = spec.get("management_ip", spec["env"]["VLLM_HOST_IP"])
                if (
                    role == "cloud"
                    and "edge" in instances
                    and len(plan["edges"]) == len(nodes) == 1
                ):
                    # Preserve the original pair rendezvous on the edge.
                    edge = instances["edge"]
                    master = edge.get("management_ip", edge["env"]["VLLM_HOST_IP"])
                spec.setdefault("args", {}).setdefault("master-addr", master)
                if "MASTER_ADDR" in spec["env"]:
                    spec["env"]["MASTER_ADDR"] = spec["args"]["master-addr"]
            if cfg.get("link"):
                # Keep rendezvous on management, runtime-derived DP endpoints on UCX.
                if spec["env"]["VLLM_HOST_IP"] != node["host"]:
                    raise ValueError("dynamic VLLM_HOST_IP must match transport host")
                if role == "edge":
                    spec.setdefault("defaults", {}).setdefault(
                        "EDGE_DEVICE", spec["env"]["ASCEND_RT_VISIBLE_DEVICES"]
                    )
                    spec["env"]["ASCEND_RT_VISIBLE_DEVICES"] = "${EDGE_DEVICE}"
            if role == "cloud":
                cloud_parallel(spec, node, cfg)
            name = role if len(nodes) == 1 else f"{role}_{index}"
            instances[name] = spec
    cfg["instances"] = instances


def prepare(model, choices: Choices, environment: Environment) -> dict:
    mode = choices.mode or "lwd"
    cfg = model.recipe(mode == "centralized")
    if choices.dynamic and (mode != "lwd" or choices.hosts is not None):
        raise ValueError("--dynamic requires LWD and replaces --hosts")
    hosts = choices.dynamic or choices.hosts
    if not hosts:
        raise ValueError("select machines explicitly with --hosts or --dynamic")
    cfg["hosts"] = hosts
    files = host_files(
        hosts,
        mode == "centralized",
        bool(choices.dynamic),
        environment.host_dir,
    )
    if mode == "centralized":
        machine = load(files["cloud"][0])
        cloud = machine["instances"]["cloud"]
        cloud.setdefault("defaults", {})["CLOUD_DEVICES"] = cloud["env"][
            "ASCEND_RT_VISIBLE_DEVICES"
        ]
        cfg["common"] = launch(machine["common"], cfg["common"])
        cfg["instances"]["cloud"] = launch(cloud, cfg["instances"]["cloud"])
    else:
        for role, paths in files.items():
            cfg["deployment"][role + "s"] = [{} for _ in paths]
    environment.relocate_weights(cfg)
    choices.apply(cfg, UniqueSafeLoader)
    if mode not in ("lwd", "centralized"):
        raise ValueError(f"unsupported deployment mode: {mode}")
    device = cfg.get("deployment", {}).get("data_plane_comm") == "device"
    if choices.link and (mode != "lwd" or choices.dynamic or device):
        raise ValueError("--link requires UCX and --hosts")
    if device:
        cfg.pop("ucx", None)
    elif mode == "lwd" and not choices.dynamic:
        if not choices.link and cfg["deployment"].get("scene") != "edge_share":
            raise ValueError(
                "select --link instance or --link request (legacy: --link static)"
            )
        if choices.link in ("instance", "request"):
            cfg["link"] = choices.link
    common = launch(cfg.get("common", {}), cfg.get("ucx", {}) if mode == "lwd" else {})
    if mode == "lwd":
        _expand_hosts(cfg, files, common)
        if cfg.get("link"):
            compile_members(cfg, common, cfg["link"], choices.gateway)
        else:
            compile_topology(cfg, common, dynamic=bool(choices.dynamic))
    instances = cfg.get("instances", {})
    if not instances:
        raise ValueError("recipe has no instances")
    if mode == "centralized" and (len(instances) != 1 or "deployment" in cfg):
        raise ValueError("centralized requires one instance and no deployment")
    for name, spec in instances.items():
        unknown = set(spec) - {
            "instance_id",
            "role",
            "model",
            "env",
            "defaults",
            "args",
            "prepend",
            "sysctl",
        }
        if unknown or spec.get("role") not in ("edge", "cloud"):
            raise ValueError(
                f"invalid instance {name}: check role and fields {sorted(unknown)}"
            )
        if mode == "centralized":
            spec = instances[name] = launch(common, spec)
        if spec["role"] == "cloud" and hasattr(model, "configure_cloud"):
            model.configure_cloud(spec["args"])
        if not spec.get("model"):
            raise ValueError(f"missing model for {name}")
        args = {
            k.replace("_", "-"): v
            for k, v in spec.get("args", {}).items()
            if v is not None
        }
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
        check_launch(cfg["layout"], instances, common)
    return cfg


def _resolve_bundle(
    recipe: str,
    choices: Choices,
    environment: Environment,
    **versions: Any,
) -> tuple[dict, dict]:
    cfg = prepare(MODELS[recipe.removesuffix("-central")], choices, environment)
    manifest = manifest_for(cfg, recipe, remote=environment.remote, **versions)
    if environment.path:
        manifest["environment"] = str(environment.path)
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
    for cmd in ("validate", "generate", "inspect"):
        x = sub.add_parser(cmd)
        x.add_argument("recipe", help="model: " + ", ".join(MODELS))
        x.add_argument(
            "-o",
            "--output",
            help="exact bundle directory (default: timestamped run under dist/)",
        )
        x.add_argument(
            "--env",
            type=Path,
            help="environment YAML (default: env.yaml in the lwdctl checkout)",
        )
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
        environment = Environment.read(args.env, UniqueSafeLoader)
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
            link=args.link,
            gateway=args.gateway,
            name=args.name,
            cloud_cidrs=tuple(args.cloud_cidr or ()),
        )
        cfg, manifest = _resolve_bundle(
            recipe,
            choices,
            environment=environment,
            target=args.target,
            vllm_ref=args.vllm_ref,
            ascend_ref=args.ascend_ref,
            vllm_repo=args.vllm_repo or environment.repos.get("vllm"),
            ascend_repo=args.ascend_repo or environment.repos.get("vllm-ascend"),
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
