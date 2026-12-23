"""Resolve local Git revisions without checking out or importing target code."""

from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path
from typing import Any

TARGETS = {"main": "origin/main", "v032": "origin/releases/v0.32.0"}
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


def _has_pcp(repo: Path, commit: str) -> bool:
    source = _git(repo, "cat-file", "blob", f"{commit}:{TOPOLOGY}")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"cannot parse {commit}:{TOPOLOGY}: {exc}") from exc
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "LwdInstance":
            fields = {
                item.target.id
                for item in node.body
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            }
            if {"id", "dp"} <= fields:
                return PCP in fields
    raise ValueError(f"unknown LwdInstance schema at {commit}:{TOPOLOGY}")


def _check_pcp(layout: dict[str, Any], supported: bool | None) -> None:
    for group in ("edges", "clouds"):
        for index, instance in enumerate(layout[group]):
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
    recipe: Path,
    profile: str | None,
    *,
    target: str | None = None,
    vllm_ref: str | None = None,
    ascend_ref: str | None = None,
    vllm_repo: Path | None = None,
    ascend_repo: Path | None = None,
) -> dict[str, Any]:
    sources = {}
    capabilities = {}
    if target or vllm_ref is not None or ascend_ref is not None:
        default = TARGETS.get(target) if target else None
        refs = {
            "vllm": (vllm_repo, default if vllm_ref is None else vllm_ref),
            "vllm-ascend": (ascend_repo, default if ascend_ref is None else ascend_ref),
        }
        for name, (path, ref) in refs.items():
            if not ref or not ref.strip():
                raise ValueError(
                    "provide both --vllm-ref and --ascend-ref or a --target"
                )
            repo = path or Path.cwd().parent / name
            commit = _git(
                repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"
            )
            sources[name] = {"ref": ref, "commit": commit}
            if name == "vllm" and cfg.get("layout"):
                capabilities["topology_pcp"] = _has_pcp(repo, commit)
    if cfg.get("layout"):
        _check_pcp(cfg["layout"], capabilities.get("topology_pcp"))
    return {
        "target": target or ("custom" if sources else "unlocked"),
        "sources": sources,
        "recipe": recipe.stem,
        "profile": profile,
        "capabilities": capabilities,
    }
