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

## Recipe model

- `mode: lwd` (default): one script per edge/cloud instance plus `topology.yaml` and `lwd_config`.
- `mode: centralized`: one standalone model-server script, with no topology or LWD config.
- `layout`: LWD topology copied into the generated bundle.
- `profiles`: optional named overrides such as APC on/off.

Centralized starting points are `recipes/dsv4-central.yaml` and `recipes/glm53-central.yaml`; LWD bundles use `recipes/dsv4.yaml` and `recipes/glm53.yaml`.

Values beginning with `@` refer to a value in the same instance's defaults or environment, for example `ASCEND_RT_VISIBLE_DEVICES: '@CLOUD_DEVICES'`. Strings containing `${NAME}` are emitted as double-quoted shell values so the variable expands when the script runs.

This first version intentionally does not create containers, manage images, provide a web page, or connect to the inference machines. Those can be added after the generated scripts and recipe schema are stable.
