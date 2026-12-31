"""Resolve local Git revisions without checking out or importing target code."""

from __future__ import annotations

import ast
import hashlib
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

TARGETS = {"main": "main", "v032": "releases/v0.32.0", "local": "HEAD"}
TOPOLOGY = "vllm/config/lwd/topology.py"
PCP = "prefill_context_parallel_size"


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(repo), *args],
        check=False,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "LC_ALL": "C"},
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode or result.stderr.startswith("warning: refname"):
        raise ValueError(f"{repo}: {args[-1]}: {result.stderr.strip()}")
    return result.stdout.strip()


def _schema(source: str, commit: str) -> dict[str, bool]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"cannot parse {commit}:{TOPOLOGY}: {exc}") from exc
    fields = {
        node.name: {
            item.target.id
            for item in node.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
        }
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }
    for name, required in (
        ("LwdInstance", {"id", "dp"}),
        ("LwdDeployment", {"scene", "data_plane_comm"}),
        ("LwdScramble", {"enable"}),
    ):
        if not required <= fields.get(name, set()):
            raise ValueError(f"unknown {name} schema at {commit}:{TOPOLOGY}")
    return {
        "placement_only": "placement_only" in fields.get("LwdCoordination", set()),
        "dynamic_membership": "dynamic_membership" in fields["LwdDeployment"],
        "on_demand": "membership_mode" in fields.get("LwdTopology", set()),
        "early_recv": "enable_early_recv" in fields.get("LwdFeatures", set()),
        "frontend_attach": "api" in fields["LwdInstance"]
        and "attach" in fields.get("LwdApi", set()),
        "topology_pcp": PCP in fields["LwdInstance"],
        "deployment_mode": "mode" in fields["LwdDeployment"],
        "scramble_device_id": "device_id" in fields["LwdScramble"],
    }


def adapt_layout(layout: dict, capabilities: dict) -> dict:
    if not capabilities:
        return layout
    result = deepcopy(layout)
    if not capabilities["placement_only"]:
        for member in [result, *result.get("edges", [])]:
            member.get("coordination", {}).pop("placement_only", None)
    deployment = result["deployment"]
    if deployment.get("dynamic_membership") and not capabilities["dynamic_membership"]:
        raise ValueError("selected vllm revision does not support dynamic membership")
    if (
        any("api" in edge for edge in layout.get("edges", []))
        and not capabilities["frontend_attach"]
    ):
        raise ValueError("selected vllm revision does not support frontend attachment")
    if capabilities["deployment_mode"]:
        deployment.setdefault("mode", 0)
    else:
        deployment.pop("mode", None)
    if "gateway" in layout and not capabilities["on_demand"]:
        raise ValueError("selected vllm revision does not support request-level links")
    features = result.setdefault("feature_ctrl", {})
    if capabilities["early_recv"]:
        features.setdefault("enable_early_recv", True)
    elif "enable_early_recv" in features:
        raise ValueError("selected vllm revision no longer supports enable_early_recv")
    if features.get("scramble") == {"enable": False} and capabilities["on_demand"]:
        features.pop("scramble")
    scramble = features.get("scramble", {})
    if not capabilities["scramble_device_id"] and "device_id" in scramble:
        if scramble["device_id"] is not None:
            raise ValueError(
                "selected vllm revision does not support scramble.device_id"
            )
        del scramble["device_id"]
    return result


def _check_pcp(layout: dict[str, Any], supported: bool | None) -> None:
    for group in ("edges", "clouds"):
        for index, instance in enumerate(layout.get(group, [])):
            if PCP not in instance:
                continue
            key = f"layout.{group}[{index}].{PCP}"
            size = instance[PCP]
            if supported is False:
                raise ValueError(
                    f"{key} is not supported by the selected vllm revision"
                )
            if type(size) is not int or size < 1:
                raise ValueError(f"{key} must be a positive integer")
            if size == 1:
                continue
            if (
                group != "clouds"
                or layout["deployment"].get("data_plane_comm", "device") != "device"
            ):
                raise ValueError(
                    f"{key} > 1 requires a cloud with data_plane_comm=device"
                )
            dps = instance.get("dp")
            if not dps or any(
                not dp.get("ranks") or len(dp["ranks"]) % size for dp in dps
            ):
                raise ValueError(
                    f"each DP needs a nonzero rank count divisible by {key}"
                )


def manifest_for(
    cfg: dict[str, Any],
    recipe: str,
    *,
    target: str,
    remote: str | None = None,
    vllm_ref: str | None = None,
    ascend_ref: str | None = None,
    vllm_repo: Path | None = None,
    ascend_repo: Path | None = None,
) -> dict[str, Any]:
    sources = {}
    capabilities = {}
    refs = {"vllm": (vllm_repo, vllm_ref), "vllm-ascend": (ascend_repo, ascend_ref)}
    for name, (path, ref) in refs.items():
        local = target == "local" and ref is None
        repo = (path or Path(__file__).resolve().parents[2] / name).resolve()
        if local:
            ref = "HEAD"
        elif ref is None:
            selected = remote
            if not selected:
                remotes = _git(repo, "remote").splitlines()
                team = [
                    r
                    for r in remotes
                    if _git(repo, "remote", "get-url", r)
                    .rstrip("/")
                    .removesuffix(".git")
                    .replace(":", "/")
                    .endswith(f"/vllm-data-comm/{name}")
                ]
                if len(team) > 1:
                    raise ValueError(f"{repo}: select --remote from {team}")
                selected = (
                    team[0] if team else (remotes[0] if len(remotes) == 1 else "origin")
                )
            ref = f"{selected}/{TARGETS[target]}"
        if not ref.strip():
            raise ValueError("repository refs must not be empty")
        if _git(repo, "rev-parse", "--show-prefix"):
            raise ValueError(f"{repo}: expected a Git repository root")
        commit = _git(
            repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"
        )
        sources[name] = {"ref": ref, "commit": commit}
        if local:
            sources[name].update(
                worktree=str(repo),
                dirty=bool(_git(repo, "status", "--porcelain")),
            )
        if name == "vllm" and (cfg.get("layout") or cfg.get("layouts")):
            if local:
                raw = (repo / TOPOLOGY).read_bytes()
                sources[name]["topology_sha256"] = hashlib.sha256(raw).hexdigest()
                source = raw.decode("utf-8")
            else:
                source = _git(repo, "cat-file", "blob", f"{commit}:{TOPOLOGY}")
            capabilities = _schema(source, str(repo) if local else commit)
    if cfg.get("layout"):
        _check_pcp(cfg["layout"], capabilities.get("topology_pcp"))
    return {
        "target": target,
        "sources": sources,
        "recipe": recipe,
        "capabilities": capabilities,
    }
