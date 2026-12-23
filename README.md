# lwdctl

`lwdctl` is a small declarative recipe generator for LWD/vLLM development deployments.

The generated Bash files are the delivery artifact and the final launch path. The generator does not start vLLM directly.

## Current commands

```bash
uv run lwdctl validate recipes/qwen36.yaml
uv run lwdctl inspect recipes/qwen36.yaml
uv run lwdctl generate recipes/qwen36.yaml --profile no-apc -o dist/qwen
bash dist/qwen/start_cloud.sh
bash dist/qwen/start_edge.sh
```

A generated bundle contains one `start_<instance>.sh` per role and, when the recipe has `layout`, a `topology.yaml` next to the scripts. The scripts are standalone and only need the target machine's existing vLLM/Ascend environment and model files.

The DSV4 LWD scripts include three host-wide sysctl settings. They are **off by default**. Only on a host where these changes are approved, set `LWDCTL_APPLY_SYSCTL=1` when launching the edge or cloud script. This changes kernel settings beyond the server process; a failed sysctl stops startup. Centralized scripts do not apply these settings.

`validate` checks the selected profile, duplicate YAML keys, deployment counts and selected argument constraints. It does not load the installed vLLM or probe network devices. Check each generated script separately with `for s in dist/*/start_*.sh; do bash -n "$s" || exit 1; done`.

## Target revisions

```bash
uv run lwdctl generate recipes/dsv4.yaml --target main --profile apc -o dist/main
uv run lwdctl generate recipes/dsv4.yaml --target v032 -o dist/v032
uv run lwdctl inspect recipes/dsv4.yaml --vllm-ref 0c34d33ed5 --ascend-ref 4388c8589
uv run lwdctl validate recipes/dsv4.yaml --target v032 --ascend-ref HEAD
```

`main` and `v032` select local `origin/main` and `origin/releases/v0.32.0` respectively in both repositories. A per-repo branch, tag or SHA overrides the preset. Without a preset supply both refs or neither. Paths default to `../vllm` and `../vllm-ascend` relative to the working directory; override with `--vllm-repo` and `--ascend-repo`. Update local refs yourself if needed. No checkout or fetch is requested; uncommitted edits are not included.

Each generation writes `manifest.yaml` with the preset, effective refs, full commits, profile and detected capabilities. Without refs or a preset it records `unlocked` and requires no Git repositories. With revisions, `inspect` returns `manifest` and `config`; `validate` includes the manifest in its JSON. Use separate output directories for different bundles.

For LWD, the first check reads `LwdInstance` from the selected vLLM commit. If the topology schema cannot be identified, generation stops. Omit `prefill_context_parallel_size` on revisions without the field. Values above 1 require a device cloud and divisible DP rank counts. The Ascend ref is recorded, not checked for runtime PCP support. This does not verify the installed software, full topology, or model compatibility.

## Recipe model

- `mode: lwd` (default): one script per edge/cloud instance plus `topology.yaml` and `lwd_config`.
- `mode: centralized`: one standalone model-server script, with no topology or LWD config.
- `layout`: LWD topology copied into the generated bundle.
- `profiles`: optional named overrides such as APC on/off.

Centralized starting points are `recipes/dsv4-central.yaml` and `recipes/glm53-central.yaml`; LWD bundles use `recipes/dsv4.yaml` and `recipes/glm53.yaml`.

Values beginning with `@` refer to a value in the same instance's defaults or environment, for example `ASCEND_RT_VISIBLE_DEVICES: '@CLOUD_DEVICES'`. Strings containing `${NAME}` are emitted as double-quoted shell values so the variable expands when the script runs.

This first version intentionally does not create containers, manage images, provide a web page, or connect to the inference machines. Those can be added after the generated scripts and recipe schema are stable.
