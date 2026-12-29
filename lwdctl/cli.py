"""Declarative LWD launch bundle generator."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from lwdctl.choices import Choices, add_options, cloud_parallel, host_files, recipe_file
from lwdctl.environment import Environment
from lwdctl.topology import check_launch, compile_members, compile_topology
from lwdctl.versions import TARGETS, adapt_layout, manifest_for

DEFAULT_CHOICES = Choices()
DEFAULT_ENVIRONMENT = Environment()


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


def deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def remove_nulls(target: dict[str, Any], overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        if value is None:
            target.pop(key, None)
        elif isinstance(value, dict) and isinstance(target.get(key), dict):
            remove_nulls(target[key], value)


def load(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    seen = seen or set()
    path = path.resolve()
    if path in seen:
        raise ValueError(f"recipe inheritance cycle: {path}")
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueSafeLoader)
    if not isinstance(data, dict):
        raise TypeError(f"expected a recipe mapping: {path}")
    if "extends" not in data:
        return data
    parents = data.pop("extends")
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or not parents:
        raise ValueError(f"extends requires a path or non-empty list: {path}")
    base: dict[str, Any] = {}
    for parent in parents:
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError(f"invalid parent recipe path in {path}: {parent!r}")
        base = deep_merge(base, load(path.parent / parent, seen | {path}))
    replace_instances = data.pop("replace_instances", False)
    merged = deep_merge(base, data)
    remove_nulls(merged, data)
    if replace_instances:
        merged["instances"] = data.get("instances", {})
        for section in ("common", "ucx"):
            if section in data:
                merged[section] = data[section]
            else:
                merged.pop(section, None)
    return merged


def scalar(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def resolve(value: Any, values: dict[str, Any]) -> Any:
    if isinstance(value, str) and value.startswith("@"):
        return values.get(value[1:], value)
    if isinstance(value, dict):
        return {k: resolve(v, values) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, values) for v in value]
    return value


def shell_env(name: str, value: Any) -> str:
    text = scalar(value)
    if isinstance(value, str) and "${" in value:
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        escaped = escaped.replace("${PYTHONPATH}", "${PYTHONPATH:-}")
        return f'export {name}="{escaped}"'
    return f"export {name}={shlex.quote(text)}"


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
                base = deep_merge(base, deep_merge(machine.get("ucx", {}), network_ucx))
            base = deep_merge(base, machine.get("lwd", {}))
            base = deep_merge(base, network_settings)
            spec = deep_merge(spec, deep_merge(machine.get("common", {}), common))
            spec = deep_merge(spec, base)
            path = machine.get("model_paths", {}).get(common.get("model"), {}).get(role)
            if path:
                spec["model"] = path
            spec = deep_merge(spec, template)
            override = node.pop("launch", {})
            if (
                not isinstance(override, dict)
                or "role" in override
                or spec.get("role") != role
            ):
                raise ValueError(f"invalid launch template for {role} {index}")
            spec = deepcopy(deep_merge(spec, override))
            remove_nulls(spec, override)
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


def prepare(
    recipe_path: Path,
    profile: str | None = None,
    choices: Choices = DEFAULT_CHOICES,
    environment: Environment = DEFAULT_ENVIRONMENT,
) -> dict[str, Any]:
    cfg = load(recipe_path)
    mode = cfg.get("mode", "lwd")
    if choices.mode and choices.mode != mode:
        raise ValueError(
            "mode conflicts with explicit recipe path; use a model name to switch modes"
        )
    if {"layout", "layouts", "link"}.intersection(cfg):
        raise ValueError(
            "layouts are generated; use deployment, --hosts and --link instead"
        )
    if "hosts" in cfg:
        raise ValueError("remove hosts from the recipe; use --hosts or --dynamic")
    if choices.dynamic and (mode != "lwd" or choices.hosts is not None):
        raise ValueError("--dynamic requires LWD and replaces --hosts")
    hosts = choices.dynamic or choices.hosts
    if not hosts:
        raise ValueError("select machines explicitly with --hosts or --dynamic")
    cfg["hosts"] = hosts
    files = host_files(
        recipe_path,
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
        cfg = deep_merge({k: machine[k] for k in ("common", "instances")}, cfg)
    if profile:
        selected = cfg.get("profiles", {}).get(profile)
        if selected is None:
            raise ValueError(f"unknown profile: {profile}")
        cfg = dict(cfg)
        cfg.pop("profiles", None)
        cfg["common"] = deep_merge(cfg.get("common", {}), selected.get("common", {}))
        for section in ("env", "args", "prepend", "defaults"):
            if section in selected:
                cfg["common"][section] = deep_merge(
                    cfg["common"].get(section, {}), selected[section]
                )
        cfg["ucx"] = deep_merge(cfg.get("ucx", {}), selected.get("ucx", {}))
        if "layout" in selected:
            raise ValueError("profiles must override deployment, not generated layout")
        if "deployment" in selected:
            cfg["deployment"] = deep_merge(
                cfg.get("deployment", {}), selected["deployment"]
            )

    def contains_null(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, dict):
            return any(contains_null(item) for item in value.values())
        if isinstance(value, list):
            return any(contains_null(item) for item in value)
        return False

    for profile_spec in cfg.get("profiles", {}).values():
        if contains_null(profile_spec):
            raise ValueError("null is only valid to remove an inherited recipe value")
    if mode == "lwd":
        plan = cfg.setdefault("deployment", {})
        for role in ("edge", "cloud"):
            cfg.setdefault("instances", {}).setdefault(role, {})
            if role not in files:
                continue
            count = len(files[role])
            nodes = plan.setdefault(role + "s", [{} for _ in range(count)])
            if (
                not isinstance(nodes, list)
                or not nodes
                or not all(isinstance(n, dict) for n in nodes)
            ):
                raise ValueError(
                    f"expected nonempty deployment.{role}s list of mappings"
                )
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
    common = deep_merge(
        cfg.get("common", {}), cfg.get("ucx", {}) if mode == "lwd" else {}
    )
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
        if (
            spec["role"] == "cloud"
            and cfg.get("share_engram_on_dp")
            and spec.get("args", {}).get("data-parallel-size", 1) > 1
            and "dp_shared_memory"
            not in common.get("args", {}).get("engram-config", {})
        ):
            spec["args"].setdefault("engram-config", {}).setdefault(
                "dp_shared_memory", True
            )
        merged = deep_merge(common, spec)
        if not merged.get("model"):
            raise ValueError(f"missing model for {name}")
        args = {
            k.replace("_", "-"): v
            for k, v in merged.get("args", {}).items()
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
    recipe: Path,
    profile: str | None,
    choices: Choices = DEFAULT_CHOICES,
    environment: Environment = DEFAULT_ENVIRONMENT,
    **versions: Any,
) -> tuple[dict, dict]:
    cfg = prepare(recipe, profile, choices, environment)
    manifest = manifest_for(cfg, recipe, profile, remote=environment.remote, **versions)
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


def render(
    recipe_path: Path, out: Path, profile: str | None = None, **versions: Any
) -> list[Path]:
    cfg, manifest = _resolve_bundle(recipe_path, profile, **versions)
    return _render(cfg, out, manifest)


def _render(cfg: dict[str, Any], out: Path, manifest: dict[str, Any]) -> list[Path]:
    mode = cfg.get("mode", "lwd")
    instances = cfg["instances"]
    out.mkdir(parents=True, exist_ok=True)
    if "layout" in cfg:
        (out / "topology.yaml").write_text(
            yaml.safe_dump(cfg["layout"], sort_keys=False),
            encoding="utf-8",
            newline="\n",
        )
    generated = []
    resolved = {}
    for name, spec in instances.items():
        role = spec["role"]
        merged = deep_merge(
            cfg.get("common", {}), cfg.get("ucx", {}) if mode == "lwd" else {}
        )
        merged = deep_merge(merged, spec)
        env = merged.get("env", {})
        defaults = merged.get("defaults", {})
        env = {k: resolve(v, {**defaults, **env}) for k, v in env.items()}
        args = {
            k.replace("_", "-"): resolve(v, {**defaults, **env})
            for k, v in merged.get("args", {}).items()
            if v is not None
        }
        model = merged["model"]
        prepend = merged.get("prepend", {})
        lines = [
            "#!/usr/bin/env bash",
            "# Generated by lwdctl. Edit the recipe and regenerate.",
            "set -euo pipefail",
            "",
        ]
        if mode == "lwd":
            filename = "topology.yaml"
            if "layouts" in cfg:
                filename = f"topology_{name}.yaml"
                (out / filename).write_text(
                    yaml.safe_dump(cfg["layouts"][name], sort_keys=False),
                    encoding="utf-8",
                    newline="\n",
                )
            lines.extend(
                [
                    'SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"',
                    f'TOPOLOGY="${{SCRIPT_DIR}}/{filename}"',
                ]
            )
        if merged.get("sysctl"):
            lines += [
                "# Host-wide tuning: opt in explicitly.",
                'if [[ "${LWDCTL_APPLY_SYSCTL:-0}" == 1 ]]; then',
            ]
            for key, value in merged["sysctl"].items():
                option = "" if key == "kernel.sched_migration_cost_ns" else "-w "
                lines.append(f"  sysctl {option}{shlex.quote(f'{key}={value}')}")
            lines.append("fi")
        for k, v in defaults.items():
            lines.append(f'export {k}="${{{k}:-{scalar(v)}}}"')
        for k, v in env.items():
            raw = merged["env"][k]
            if (
                cfg.get("link")
                and raw in ("@CLOUD_DEVICES", "@NIC_NAME")
                and raw[1:] in defaults
            ):
                v = "${" + raw[1:] + "}"
            lines.append(shell_env(k, v))
        for k, v in prepend.items():
            lines.append(f'export {k}="{scalar(v)}${{{k}:+:${k}}}"')
        lines += [
            "",
            f'MODEL_PATH="${{MODEL_PATH:-{model}}}"',
            "",
            'vllm serve "$MODEL_PATH" \\',
        ]
        for key, val in args.items():
            if key == "additional-config":
                continue
            flag = "--" + key.replace("_", "-")
            if (
                cfg.get("link")
                and key == "port"
                and merged["args"].get(key) == "@API_PORT"
            ):
                lines.append(f'  {flag} "$API_PORT" \\')
                continue
            if val is True:
                lines.append(f"  {flag} \\")
            elif val is False:
                lines.append(f"  --no-{key.replace('_', '-')} \\")
            else:
                lines.append(f"  {flag} {shlex.quote(scalar(val))} \\")
        extra = args.get("additional-config", {})
        if mode == "lwd":
            lwd_config = {
                "path": "${TOPOLOGY}",
                "role": role,
            }
            if "instance_id" in spec:
                lwd_config["instance_id"] = spec["instance_id"]
            extra = deep_merge(extra, {"lwd_config": lwd_config})
        resolved[name] = {
            "role": role,
            "model": model,
            "defaults": defaults,
            "env": env,
            "prepend": prepend,
            "sysctl_opt_in": merged.get("sysctl", {}),
            "args": {**args, **({"additional-config": extra} if extra else {})},
        }
        if extra:
            encoded = json.dumps(extra, separators=(",", ":")).replace('"', '\\"')
            lines.append(f'  --additional-config "{encoded}"')
        else:
            lines[-1] = lines[-1].removesuffix(" \\")
        target = out / f"start_{name}.sh"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        target.chmod(0o755)
        generated.append(target)
    (out / "resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=True), encoding="utf-8", newline="\n"
    )
    (out / "manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8", newline="\n"
    )
    return generated


def main() -> int:
    p = argparse.ArgumentParser(prog="lwdctl")
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("validate", "generate", "inspect"):
        x = sub.add_parser(cmd)
        x.add_argument("recipe")
        x.add_argument(
            "-o",
            "--output",
            help="bundle directory (default: dist for explicit paths, dist/<recipe>/<hosts>/<target> for short names)",
        )
        x.add_argument("--profile")
        x.add_argument(
            "--env",
            type=Path,
            help="environment YAML (default: env.yaml in the lwdctl checkout)",
        )
        x.add_argument(
            "--target",
            choices=TARGETS,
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
        recipe = recipe_file(args.recipe, args.mode)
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
        target = args.target
        if args.vllm_ref is None and args.ascend_ref is None:
            target = target or environment.target or "local"
        cfg, manifest = _resolve_bundle(
            recipe,
            args.profile,
            choices,
            environment=environment,
            target=target,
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
            if args.output is None and (recipe != Path(args.recipe) or args.dynamic):
                out = out / recipe.stem / manifest["hosts"] / manifest["target"]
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
            files = _render(cfg, out, manifest)
            print(
                json.dumps({"generated": [str(x) for x in files]}, ensure_ascii=False)
            )
        return 0
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        print(f"lwdctl: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
