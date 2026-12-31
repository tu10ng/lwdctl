# lwdctl

`lwdctl` is a launch script generator for LWD/vLLM development deployments.

The generated Bash files are the delivery artifact and the final launch path. The generator does not start vLLM directly.

## Run inside an existing container

Run in the same Linux container and network namespace as inference. No environment YAML or host inventory is needed for `--role`. Probe prints JSON without starting services; local generation probes again and saves the snapshot in the bundle manifest, not a shared cache.

```bash
cd /home/nightshift/lwdctl
uv run lwdctl probe

# On 195 (cloud), using the checked-out sources:
uv run lwdctl generate qwen36 --target local --role cloud --link instance --cloud-tp 2 -o dist/cloud
# On 194 (edge), allow discovery only at the cloud transport address:
uv run lwdctl generate qwen36 --target local --role edge --link instance --cloud-cidr 195.32.1.2/32 -o dist/edge
```

Each command generates only its local script and `topology_<role>.yaml`. Check the selected cards, library paths and source revisions before running `bash dist/cloud/start_cloud.sh` or `bash dist/edge/start_edge.sh` on the respective node. For request links replace `--link instance` with `--link request` on both and replace the edge CIDR with `--gateway URL`. Set `--name` if multiple members of the same role share an IP. No peer compatibility, port availability, NPU occupancy or connectivity checks are performed.

- The probe looks for IPv4/RDMA mappings, Ascend IDs, local Git checkouts, CANN, UCX, jemalloc and model directories with `config.json` in common locations. It does not import vLLM or test ABI compatibility. It is not a full filesystem scan.
- Resolve ambiguous networks with `--transport-ip`, `--management-ip`, `--rdma DEVICE:PORT`. If RDMA mapping is unavailable supply both transport IP and RDMA device. Resolve library choices with `--ucx-lib DIR` and `--jemalloc FILE` only after checking ownership. UCX is required; missing jemalloc is omitted. Use trusted containers, repositories and weights only.
- By default take the first visible IDs needed by TP × DP, **not necessarily idle cards**. Override with `--edge-device` or `--cloud-devices`. Model resolution uses the recipe path first, then a unique directory with the same basename; override with `--set cloud.model=/path` or `--set edge.model=/path`.

### Inventory-based generation (including offline and static bundles)

```bash
cd /home/nightshift/lwdctl
uv run lwdctl generate dsv41 --target v032 --link instance --hosts 194-189 -o dist/base
uv run lwdctl generate dsv41 --target v032 --centralized --hosts 189 -o dist/control
uv run lwdctl generate dsv41 --target v032 --link instance --hosts 194-189 --cloud-tp 2 --cloud-dp 4 --max-model-len 262144 -o dist/dp4
uv run lwdctl generate dsv4 --target v032 --link instance --hosts 194-189 --apc -o dist/apc
```

From elsewhere: `uv run --project /home/nightshift/lwdctl lwdctl generate dsv41 --target v032 --link instance --hosts 194-189`. The old `env.yaml` is no longer read; `--env` has been removed. Use model names, not YAML recipe paths. Output paths remain relative to the caller.

Select machines and `--target local|main|v032` **for generate, validate and inspect**, even with two explicit refs. For UCX clusters also select `--link instance` or `--link request`. Legacy fixed pairs require `--link static`. Centralized runs take one cloud ID. Neither recipes nor environment files select machines.

Use `--host-dir DIR` for a custom inventory and `--set cloud.model=PATH` or `--set edge.model=PATH` for weights. Relative CLI paths resolve from the working directory. Repository paths select code to inspect, not the interpreter or PYTHONPATH on a remote node. Ensure both nodes run matching sources.

Compare `manifest.yaml` for source revisions and placement, `resolved.yaml` for per-instance launch arguments and environment, and `topology.yaml` for LWD connections. These are generation-time values, not runtime measurements. Avoid including secrets in overrides or shared bundles.

## Dynamic UCX clusters (v0.32)

```bash
uv run lwdctl generate qwen36 --target v032 --hosts 194-195 --link instance -o dist/scan
uv run lwdctl generate qwen36 --target v032 --hosts 194-195 --link request --gateway http://gateway.example:8080/gateway-qwen36/v1/chat/completions -o dist/request
# On cloud 195, then edge 194, with the corresponding topology beside each script:
bash dist/request/start_cloud.sh
EDGE_DEVICE=3 bash dist/request/start_edge.sh
```

Pass `--gateway URL` on `--link request` when generating an edge (including `--hosts` bundles, `inspect` and `validate`). A standalone cloud and other modes reject it. Supply the full chat route, not a console address or provider credential. The gateway must already route to the desired cloud coordination listener, not the inference API. Selecting hosts does **not** modify or restrict gateway routing. Check both management and transport routes before launch; no network settings are changed.

Instance mode scans only selected cloud IPs at the configured coordination base (18000 by default), with explicit DP rows. Request mode omits discovery and DP rows; vLLM derives DP endpoints from the transport `VLLM_HOST_IP`. Cloud gateway HTTP uses the management address when available. Both modes use identical scripts, stable inventory names and separate per-member topologies. Multi-host example: `--hosts 194,18-189,232 --link instance`; numbered scripts use matching numbered topologies. Default output adds `/instance` or `/request` before the run timestamp. The older `--dynamic` form below generates a single scan member only.

## Current commands

```bash
uv run lwdctl validate qwen36 --target v032 --link instance --hosts 194-189
uv run lwdctl inspect qwen36 --target v032 --link instance --hosts 194-189
uv run lwdctl generate qwen36 --target v032 --link instance --hosts 194-189 --no-apc -o dist/qwen
bash dist/qwen/start_cloud.sh
bash dist/qwen/start_edge.sh
```

Dynamic pairs use `topology_edge.yaml` and `topology_cloud.yaml` next to the respective scripts. Static and single-member bundles use `topology.yaml`.

The DSV4 LWD scripts include three host-wide sysctl settings. They are **off by default**. Only on a host where these changes are approved, set `LWDCTL_APPLY_SYSCTL=1` when launching the edge or cloud script. This changes kernel settings beyond the server process; a failed sysctl stops startup. Centralized scripts do not apply these settings.

`validate` checks duplicate YAML keys, deployment counts and selected argument constraints. It does not load the installed vLLM or probe network devices. Check each generated script separately with `for s in dist/*/start_*.sh; do bash -n "$s" || exit 1; done`.

## One-off experiments

Use `--target local` for working trees or an explicit release/main target for committed sources.

```bash
uv run lwdctl generate dsv4 --target v032 --link instance --hosts 194-189 --cloud-tp 2 --cloud-dp 4
uv run lwdctl generate dsv4 --target v032 --centralized --hosts 232 --cloud-tp 8 --cloud-dp 2 -o dist/control
uv run lwdctl generate glm53 --target v032 --lwd --link static --hosts 18-232 --apc \
  --set args.max-num-seqs=256 --set cloud.env.VLLM_LWD_LOG_LEVEL=DEBUG -o dist/run1
uv run lwdctl inspect dsv4 --target v032 --link instance --hosts 194-189 --set cloud.0.tp=4 --set cloud.0.dp=2
```

All four models support both modes subject to resource limits. Centralized uses only the cloud. The selected machine supplies device lists, NICs and library paths. For LWD, a host's `model_paths` can remap a baseline model path per role. Check weights on new machines; use `--set edge.model=/path` if needed. Qwen36 defaults to four visible cloud devices.

Each model recipe defines `cloud.tp` and `cloud.dp` shared by centralized and LWD. Defaults: DSV4 and DSV4.1 TP8, Qwen36 TP4, GLM53 TP16 (232); all DP1. Changing hosts or DP **never** resizes TP. Insufficient visible devices cause an error, not an automatic adjustment. Override both explicitly when needed. `--max-model-len` and `--apc` / `--no-apc` override common model arguments. Generation does not guarantee model compatibility: DSV4 Hash routing on ae21874881 rejects DP>1. Use a separate recipe for a different quantized checkpoint, not automatic hardware selection.

## Cards and overrides

```bash
uv run lwdctl generate qwen36 --target v032 --link instance --hosts 194-195 \
  --edge-device 3 --cloud-devices 0,1 --cloud-tp 2
uv run lwdctl generate dsv41 --target v032 --centralized --hosts 189 \
  --cloud-devices 2,3,4,5 --cloud-tp 4 --set cloud.args.speculative-config=null
```

Select one edge card and a comma-separated list of cloud cards. TP and DP do not change with card selection. Each cloud needs at least TP x DP distinct IDs. This checks the selection, not the physical hardware. At launch `EDGE_DEVICE` and `CLOUD_DEVICES` override the script's selection in all modes; such changes are not checked by the generator or reflected in snapshots. Unset them to use the generated selection.

After assembling each machine, apply shortcuts, then repeated `--set` in order (last wins). Values use YAML types; `null` removes a key from the assembled settings. Public paths:

- `args.max-num-seqs=8` or `env.VLLM_LOGGING_LEVEL=DEBUG` for every selected machine.
- `cloud.args.gpu-memory-utilization=0.92`, `edge.model=/weight/test`, `cloud.env.VLLM_LWD_LOG_LEVEL=DEBUG` for a role. Nested argument fields such as `cloud.args.engram-config.dp_shared_memory=false` are supported.
- `cloud.1.tp=2`, `cloud.1.dp=1`, `cloud.1.devices=4,5`, `edge.0.args.port=9800` for a zero-based index in CLI order. Use role fields rather than raw TP/DP flags or the visible-devices environment variable.
- `deployment.ctrl_port=5550` for topology settings. Use dedicated scene, link and data-plane flags.

Old `instances.*`, `common.*`, `ucx.*` and `deployment.clouds/edges.*` override paths are not accepted. Set UCX variables with `env.UCX_...`. `--early-recv` and `--no-early-recv` apply to LWD only. Default output is `dist/<recipe>/<hosts>/<target>/[mode suffixes]/YYYYMMDD-HHMMSS-ffffff/` (local time). Scripts and topologies keep stable filenames inside each run. Explicit `-o` uses the exact directory without a timestamp; choose a fresh path to avoid overwrites or stale files. No source YAML is modified.

## Target revisions

```bash
uv run lwdctl generate dsv4 --link static --hosts 194-189 --target main --apc -o dist/main
uv run lwdctl generate dsv4 --link instance --hosts 194-189 --target v032 -o dist/v032
uv run lwdctl inspect dsv4 --target v032 --link static --hosts 194-189 --vllm-ref 0c34d33ed5 --ascend-ref 4388c8589
uv run lwdctl validate dsv4 --link instance --hosts 194-189 --target v032 --ascend-ref HEAD
```

`--target local` reads the actual vLLM working-tree topology, including uncommitted edits. Both repositories record HEAD, worktree path and dirty status; the topology digest identifies the inspected bytes. This is not a backup of dirty changes. Explicit `--vllm-ref HEAD --ascend-ref HEAD` instead selects committed files. Explicit refs override the selected target for those repositories.

`main` and `v032` select local remote-tracking `main` and `releases/v0.32.0` respectively in both repositories. Prefer a unique vllm-data-comm remote, otherwise the sole remote or origin; override with `--remote`. A per-repo branch, tag or SHA overrides the preset. Repository discovery checks sibling directories, Python paths and common workspaces such as `/vllm-workspace`; override with `--vllm-repo` and `--ascend-repo`. Update local refs yourself if needed. No checkout or fetch is requested; revision targets exclude uncommitted edits.

Each generation writes `manifest.yaml` with the preset, effective refs, full commits and detected capabilities. For all targets, `inspect` returns `manifest` and `config`; `validate` includes the manifest in its JSON. Use separate output directories for different bundles.

For LWD, the generator reads topology dataclass fields from the selected vLLM commit. It retains or adds `deployment.mode: 0` only where required, removes obsolete null `scramble.device_id` and rejects a non-null value on revisions without that field. If the topology schema cannot be identified, generation stops. Omit `prefill_context_parallel_size` on revisions without the field. Values above 1 require a device cloud and divisible DP rank counts. The Ascend ref is recorded, not checked for runtime PCP support. This does not verify the installed software, full topology, or model compatibility.

## Centralized comparisons

```bash
uv run lwdctl generate dsv41 --target v032 --centralized --hosts 189 --cloud-tp 4 --cloud-dp 2
uv run lwdctl generate qwen36 --target v032 --centralized --hosts 189
```

These local comparison recipes retain the cloud checkpoint and speculative decoding parameters (DSpark or MTP) without topology, LWD config or UCX settings. They are not upstream hardware benchmarks. Qwen36 defaults to four visible devices in both modes. For DSV4.1 valid Engram TP sizes are 1, 2, 4 or 8; on 16 devices use DP2 x TP8 or DP4 x TP4 to use all devices. Multi-DP DSV4.1 defaults to `engram-config.dp_shared_memory=true`; check shared IPC and available `/dev/shm`. DP1 does not set this flag.

## Static device data plane

```bash
uv run lwdctl generate dsv4 --target v032 --data-plane device --hosts 194-189 --cloud-tp 2 --cloud-dp 4
uv run lwdctl generate qwen36 --target v032 --data-plane device --scene edge_share --hosts 194-189,232 --cloud-tp 2 --cloud-dp 2
uv run lwdctl generate glm53 --target v032 --data-plane device --hosts 194,18-189,232 --cloud-tp 4 --cloud-dp 2
```

`--data-plane host` is the default. Device mode builds one HCCL world: physical edges first, then each cloud in selection order, then its DP and TP indices. Edge DP rows and attached frontends reuse the physical edge allocation. In the first example the edge owns rank 0 and the four cloud DPs own 1–2, 3–4, 5–6 and 7–8. Unlike host mode, the layout therefore depends on effective TP as well as DP. No host buffers, UCX configuration, host QoS or `data_port` are generated. Control listeners remain; multi-instance `lwd_cluster` also uses coordination. All scripts share the first edge launch address and master port. Verify cross-host NICs, HCCL connectivity, Gloo and master port access before launching; use role or per-node launch overrides if needed. Only static PCP=1 is generated. Dynamic membership is host-only. Default output adds a `device` subdirectory after any scene suffix.

## Static host clusters

Use explicit experiment options instead of derived YAML files:

```bash
uv run lwdctl generate dsv4 --link static --hosts 194-189 --cloud-tp 2 --cloud-dp 4 --target main -o dist/dp4
uv run lwdctl generate dsv4 --target v032 --link static --hosts 194-189 --set args.max-num-seqs=8 --set args.max-num-batched-tokens=4096
uv run lwdctl generate glm53 --target v032 --link static --hosts 18-232 --set cloud.args.speculative-config=null
```

Each machine uses its transport address before launch-network overrides. For static LWD use `--set cloud.0.host=...` to change it independently. Edge TP and DP default to 1; clouds inherit the recipe. The generator checks literal visible-device lists, not hardware or model capacity.

The edge **launches with DP 1**. Both topology lists have `cloud.dp` logical entries, with ports only on the cloud. `deployment.ctrl_port` defaults to 5558; `deployment.data_port` defaults to the control base plus `max(2, cloud.dp)`. Each range increments by one per DP. For DP4 the ports are 5558–5561 and 5562–5565. Set both bases explicitly if the machine reserves other ports. No live availability probe is performed.

All models share `lwdctl/recipes/common.py`: `deployment.scene` defaults to `lwd_cluster`, early receive defaults on only on revisions supporting it, and QoS and host settings belong to `deployment`. For the former GLM scene use `--scene edge_share`. On older revisions only, for the former Qwen36/DSV4.1 settings use `--no-early-recv --set deployment.ctrl_port=5550 --set deployment.data_port=5700`. These options are model-independent. The machine may define a separate launch network; it never changes the generated transport addresses. Static host placement uses one engine per machine; shared frontends are described below. For HCCL use the static device option below. This example checks generation, not inference on the target hardware.

### Multiple independent machines

```bash
uv run lwdctl generate dsv4 --target v032 --link static --hosts 194-189,232 --cloud-tp 2 --cloud-dp 4
uv run lwdctl generate glm53 --target v032 --link static --hosts 194,18-232 --cloud-tp 4 --cloud-dp 2
uv run lwdctl generate dsv4 --target v032 --link static --hosts 194,18-189,232 --cloud-tp 2 --cloud-dp 4 \
  --set cloud.1.tp=4 --set edge.1.model=/path/to/weights
```

`--hosts` selects comma-separated edges before `-` and clouds after it. Each ID resolves to `lwdctl/hosts/<role>-<id>.yaml`. Check transport reachability, NICs and weights before combining machines from different networks. A role with one instance keeps `start_edge.sh` or `start_cloud.sh`; otherwise run `start_edge_0.sh`, `start_edge_1.sh`, etc. on the corresponding hosts, each beside the same topology. The manifest lists launch addresses, IDs and parallel sizes for multi-instance bundles. Each independent process group defaults to its own launch IP for `master-addr` in multi-instance mode. Single pairs retain the edge rendezvous.

`lwd_cluster` connects every edge to every cloud. All clouds must use the same DP, but TP may be explicitly overridden per machine. `--cloud-tp` and `--cloud-dp` apply to all clouds; use `--set cloud.1.devices=4,5 --set cloud.1.tp=2` for the second cloud only (DP1). Multi-instance generation enables coordination on every instance. For both static and dynamic edges, lwdctl writes `placement_only: true` only if the selected vLLM revision still declares that field. Regenerate old bundles after upgrading vLLM. Each cloud DP also listens on `deployment.coord_port + dp_idx`, defaulting to the first port after both other ranges (5566–5569 for DP4). Open these ports only to trusted peers.

### Shared edge engine (static)

```bash
uv run lwdctl generate qwen36 --target v032 --scene edge_share --hosts 194-189,232 --cloud-tp 2 --cloud-dp 2
```

Select **one** physical edge and up to eight distinct clouds. Each logical edge connects only to the cloud with the same index. Copy the same topology to every machine. Start each cloud on its own host; on the edge run `start_edge_0.sh` (primary) and `start_edge_1.sh` (attached frontend) in separate terminals without waiting for the primary to finish initialization. Only the primary starts the engine. A single cloud keeps the original unsuffixed scripts. Every cloud DP has a coordination listener, including single-pair edge_share.

HTTP ports start at the edge recipe port and increment by frontend index. For example, use `--set edge.args.port=9800` for 9800 and 9801. The registration endpoint uses the edge transport IP and `deployment.rpc_port` (8100); `deployment.api_bind_base_port` reserves 16 engine IO ports from 61000. Default edge_share output adds an `edge_share` subdirectory to avoid mixing scripts with a full mesh.

### Dynamic membership (one independent bundle per host)

```bash
uv run lwdctl generate qwen36 --target v032 --dynamic cloud-189 --cloud-tp 2 --cloud-dp 2
uv run lwdctl generate qwen36 --target v032 --dynamic edge-194 --cloud-cidr 189.32.1.2/32
```

Use the local script and topology together on **that node only**. The cloud declares its own DPs, not an edge inventory. The edge only declares local DP0; repeat `--cloud-cidr` for approved cloud transport ranges (up to 1024 addresses total). The generator makes no network connections. Discovery is performed by the LWD runtime. Only use trusted networks; member names and candidate ranges are not authentication. By default cloud DP0 listens for coordination on 18000 and subsequent DPs increment by one. For a different base use `--set deployment.coord_port=18020` on the cloud and `--set deployment.discovery.coord_ports=[18020]` on the edge. Edge coordination is enabled without an external gateway.

`--dynamic` replaces `--hosts`; the member name defaults to the host ID, e.g. `cloud-189`. Use `--name` for an explicit unique identity and `-o` for separate experiments. Both scenes use independent engines in dynamic mode, **not** static frontend attachment. Use the same scene on peers. Dynamic membership requires host in_process and compatible sources. Output uses `dist/<recipe>/<role-id>/<target>` with the same scene suffix and run timestamp as static mode.

## Recipes and migration

Use the model name (`dsv4`, `dsv41`, `glm53`, `qwen36`) and add `--centralized` for a cloud-only comparison. Replace `--profile apc` / `--profile no-apc` with `--apc` / `--no-apc`. YAML recipe paths and inheritance are no longer supported. If `host_dir` pointed at the old built-in `recipes/hosts`, remove that setting. Custom machine inventories remain standalone YAML files.

Each model has one `lwdctl/recipes/<model>.py`. `recipe(centralized, nic, ip)` returns fresh `common`, `cloud` and (for LWD) `edge` settings per machine. `configure_cloud(args)` in `dsv41.py` runs after final TP/DP selection. Register new modules in `MODELS` in `cli.py`.

For custom inventories, copy a current built-in host file. Move the transport IP, NIC and card list to top-level `host`, `nic`, `devices`. Place environment, flags and library paths in `env`, `args`, `prepend` directly. Use `dynamic_devices` for a different dynamic selection. Remove old `instances`, `defaults` and `@` references. The tool does not launch processes or connect to inference machines.
