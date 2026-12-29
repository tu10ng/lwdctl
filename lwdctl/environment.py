"""Environment facts are independent of recipe and experiment policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import yaml

from lwdctl.versions import TARGETS


@dataclass(frozen=True)
class Environment:
    path: Path | None = None
    host_dir: Path | None = None
    weights_root: str | None = None
    repos: dict[str, Path] = field(default_factory=dict)
    target: str | None = None
    remote: str = "origin"
    gateway_urls: dict[str, str] = field(default_factory=dict)

    @classmethod
    def read(cls, path: Path | None, loader: type) -> Environment:
        if path is None:
            path = Path(__file__).resolve().parents[1] / "env.yaml"
            if not path.exists():
                return cls()
        path = path.expanduser().resolve()
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=loader)
        keys = {"host_dir", "weights_root", "repos", "target", "remote", "gateway_urls"}
        if isinstance(data, dict) and "hosts" in data:
            raise ValueError(
                f"{path}: remove hosts; select machines with --hosts or --dynamic"
            )
        if not isinstance(data, dict) or data.keys() - keys:
            raise ValueError(f"{path}: expected environment keys {sorted(keys)}")
        from urllib.parse import urlsplit

        urls = data.pop("gateway_urls", {})
        if not isinstance(urls, dict):
            raise TypeError("gateway_urls must map served model names to URLs")
        for model, url in urls.items():
            parsed = urlsplit(url if isinstance(url, str) else "")
            if (
                not isinstance(model, str)
                or not model
                or parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username is not None
                or parsed.query
                or parsed.fragment
                or parsed.port == 0
                or not parsed.path.endswith("/v1/chat/completions")
                or any(c.isspace() for c in url)
            ):
                raise ValueError(
                    "gateway_urls requires full HTTP(S) chat completion URLs without credentials or query strings"
                )
        repos = data.pop("repos", {})
        if not isinstance(repos, dict) or repos.keys() - {"vllm", "vllm-ascend"}:
            raise ValueError("repos expects vllm and/or vllm-ascend paths")
        if not all(
            isinstance(v, str) and v.strip() for v in (*data.values(), *repos.values())
        ):
            raise ValueError(f"{path}: expected non-empty strings")
        if data.setdefault("target", "local") not in TARGETS:
            raise ValueError(f"unknown environment target: {data['target']}")
        if (
            "weights_root" in data
            and not PurePosixPath(data["weights_root"]).is_absolute()
        ):
            raise ValueError("weights_root must be an absolute container path")

        def local(value: str) -> Path:
            return (path.parent / Path(value).expanduser()).resolve()

        if "host_dir" in data:
            data["host_dir"] = local(data["host_dir"])
        return cls(
            path=path,
            gateway_urls=urls,
            repos={k: local(v) for k, v in repos.items()},
            **data,
        )

    def relocate_weights(self, cfg: dict) -> None:
        if self.weights_root:
            for spec in (cfg.get("common", {}), *cfg["instances"].values()):
                if model := spec.get("model"):
                    spec["model"] = str(
                        PurePosixPath(self.weights_root) / PurePosixPath(model).name
                    )
