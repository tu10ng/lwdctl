# lwdctl：给 AI 的项目说明与操作手册

适用基线：[tu10ng/lwdctl @ 1ae6613](https://github.com/tu10ng/lwdctl/tree/1ae6613)。本文可单独交给 AI，不依赖此前对话。若实际检出版本不同，先看 `git rev-parse --short HEAD`、`uv run lwdctl --help` 和 `uv run lwdctl generate --help`，按当前代码核对接口。

## 1. 你在协助做什么

**最终目标是中央管理多台服务器上的 LWD 推理实验。当前版本是部署在各推理容器里的本地 CLI，不是已经运行的中央管理平台。**

LWD 是边云分层推理。Edge 与 Cloud 是独立的 vLLM 进程，依靠拓扑和通信配置协同。lwdctl 不实现推理协议；它把模型默认参数、运行环境、用户实验意图和目标 vLLM 版本合成启动脚本与拓扑，也能生成不拆边云的集中式对照实验。

- **现在能做**：只读探测当前容器；检查配置；预览或生成 Bash 脚本、拓扑、版本与参数快照。既支持各节点独立生成，也保留在一处为多机生成的方式。
- **现在不能做**：远程登录、部署容器、预留空闲卡、启动或停止服务、确认跨机连通性、配置网关、证明模型可运行。`run`、`start`、`ps`、`logs`、`agent` 都不是当前子命令。
- **后续方向**：先做好本地探测与生成，再增加本地进程管理；将这些能力通过 Agent 暴露给中央管理器，最后统一编排实验、收集状态和日志。不要为未来功能提前增加一堆配置层。

设计原则：**用户指定想做的实验，系统发现可观测的事实。** 一台物理机可以有多个容器，UCX、CANN、权重和源码路径属于运行环境，不是物理机永久属性。不要让用户先手写环境 YAML、逐台 export 路径或修改模型源码。自动探测无法唯一确定时，展示候选、解释差异，只让用户确认有歧义的项。

## 2. 先选工作方式

| 用户意图 | 用法 | 信息来源与边界 |
|---|---|---|
| 看当前容器有什么 | `probe` | 实时输出 JSON，无需模型和 `--target` |
| 在实际推理容器生成本端脚本（首选） | `--role edge` 或 `--role cloud` | 自动重新 probe，不读取机器清单；仅支持 `--link instance` 和 `--link request` |
| 在一处生成整组边云脚本 | `--hosts 194-195 --link instance` | 读取内置或 `--host-dir DIR` 指定的机器清单，不会探测远端 |
| 固定拓扑、共享边端或 HCCL | `--hosts ...` 配合 `--link static`、`--scene edge_share` 或 `--data-plane device` | 静态模式；device 不加 `--link` |
| 集中式对照 | `--centralized --hosts 189` | 单个云端，不加 `--link` 或 `--role` |
| 旧版单机清单生成 | `--dynamic edge-194 --cloud-cidr 195.32.1.2/32` | 按机器 ID 查清单，仅扫描模式，不是实时 probe |

`--role`、`--hosts`、`--dynamic` 三选一。`--hosts 194,18-189,232` 表示左边两台 edge、右边两台 cloud；它们是独立实例，不是跨机 TP。机器编号是清单 ID，不应凭编号猜 IP。

## 3. 第一轮真机操作：194 边端 + 195 云端

以下命令为 Bash 示例。两端都应在**实际运行推理的容器**中执行，使用相同版本的 lwdctl，并核对两端的 vLLM、vLLM-Ascend、模型和通信策略。`/home/nightshift/lwdctl` 是示例检出位置。先在两端分别运行：

```bash
cd /home/nightshift/lwdctl
git rev-parse --short HEAD
uv run lwdctl probe
```

检查 `network.interfaces`、`rdma`、`devices`，以及 `software.ucx`、`cann`、`jemalloc`、`repos`、`revisions`、`models` 和两组 `warnings`。`probe` 给出的是候选和观测结果，不代表动态库已成功加载或设备空闲。无需把 JSON 手工保存后再传给生成器。

历史机位信息仅用于对照：194 的传输 IP 为 `194.32.1.2`、管理 IP 为 `76.76.26.194`；195 分别为 `195.32.1.2`、`76.76.26.195`。**以本轮实际探测为准**。以下假定 195 的传输地址仍是 `195.32.1.2`，两端当前检出均支持动态组网，输出目录尚未使用。

### A. 实例级建链：Edge 扫描指定 Cloud 地址

195 云端：

```bash
uv run lwdctl generate qwen36 --target local \
  --role cloud --link instance --cloud-tp 4 -o dist/cloud
```

194 边端：

```bash
uv run lwdctl generate qwen36 --target local \
  --role edge --link instance --cloud-cidr 195.32.1.2/32 -o dist/edge
```

`--cloud-cidr` 指向云端**传输 IP**，`/32` 只允许扫描这一台。可重复指定，限可信网络。云端默认协调端口从 18000 开始；变更时云侧 `--set deployment.coord_port=18020`，边侧同步加 `--set 'deployment.discovery.coord_ports=[18020]'`。

### B. 请求级建链：由已有网关路由

195 云端不传网关地址：

```bash
uv run lwdctl generate qwen36 --target local \
  --role cloud --link request --cloud-tp 4 -o dist/request-cloud
```

194 边端传完整路由，不传 CIDR。下面是示例地址，实际使用前确认路由：

```bash
uv run lwdctl generate qwen36 --target local \
  --role edge --link request \
  --gateway http://76.76.7.155:8080/gateway-qwen36/v1/chat/completions \
  -o dist/request-edge
```

网关须事先指向云端协调监听器，不是模型推理 API。URL 必须以 `/v1/chat/completions` 结尾，不带账号、密钥、查询参数或片段。请求模式不写扫描清单或显式 DP 行，不手填 DP 监听端口。用 `--hosts` 一次生成两端时也要传 `--gateway`，因为其中包含 edge。

### C. 检查和启动是两件事

把上述命令的 `generate` 换成 `inspect` 可预览最终配置；换成 `validate` 可检查生成器支持的约束。两者均不生成文件。`--role` 下两者照样探测本机。`validate` 不是完整的 vLLM 参数、拓扑运行时或硬件验收。

以 A 为例，分别在对应容器检查：

```bash
# 195
bash -n dist/cloud/start_cloud.sh
# 194
bash -n dist/edge/start_edge.sh
```

确认卡未被其他任务占用、IP 和权重正确、允许实际启动后，才分别执行：

```bash
# 195，独立终端
bash dist/cloud/start_cloud.sh 2>&1 | tee dist/cloud/cloud.log
# 194，另一个终端
bash dist/edge/start_edge.sh 2>&1 | tee dist/edge/edge.log
```

不应把 `bash -n` 通过当成服务启动成功。请求模式需实际发起请求，再结合边云建链日志、网关状态和推理结果验收。未获授权不要替用户启动服务或修改整机设置。

## 4. 版本、模型与实验参数

`generate`、`inspect`、`validate` 都必须显式传 `--target`，即便同时指定了两个 Git ref。

- `local`：读两份源码工作树，包含未提交的 vLLM 拓扑修改。**不是**“自动选择本机角色”的开关。当前检出如果没有动态组网能力，生成失败是合理的。
- `main` / `v032`：分别读取本地已有的远端跟踪 `main` / `releases/v0.32.0`，不 fetch、不切分支、不替换运行中的软件。不能靠换 `--target` 让旧运行时支持新功能。
- 可用 `--vllm-repo`、`--ascend-repo`、`--remote`、`--vllm-ref`、`--ascend-ref` 消除歧义。两份源码仓库都需要。工具主要按 vLLM 拓扑源码做能力适配，不保证 Ascend 和所有启动参数兼容。
- 四个模型名：`qwen36` 默认云 TP4，`dsv4` 和 `dsv41` 默认 TP8，`glm53` 默认 TP16；均默认 DP1。可用 `--cloud-tp`、`--cloud-dp` 调整。能生成不代表对应模型在该并行度下能跑通。
- 本机模式默认按探测顺序取所需设备，不检测空闲情况。边端一张卡 `--edge-device 3`；云端例如 `--cloud-tp 2 --cloud-dp 1 --cloud-devices 4,5`。卡号不改变 TP/DP，云端至少需要 TP × DP 张不同的卡。运行时 `EDGE_DEVICE` / `CLOUD_DEVICES` 可以覆盖，生成快照不会跟着更新。

### 临时增删参数：优先 `--set`，不要改 recipe

```bash
uv run lwdctl inspect qwen36 --target local --role cloud --link instance \
  --cloud-tp 2 --cloud-devices 4,5 --max-model-len 32768 --no-apc \
  --set args.max-num-seqs=128 \
  --set cloud.args.gpu-memory-utilization=0.90 \
  --set cloud.env.VLLM_LWD_LOG_LEVEL=DEBUG \
  --set cloud.args.speculative-config=null
```

- 顺序：模型和机器配置 → 快捷参数 → 依次应用 `--set`，后者覆盖前者。值按 YAML 类型解析，复杂值用 Shell 单引号包好。
- `args.KEY` 是 `vllm serve` 参数，`env.KEY` 是环境变量。无角色前缀作用于本次所有实例；`edge.` / `cloud.` 仅作用于相应角色。多机模式 `cloud.1` 是命令行中第二台云，不是机器编号。
- 普通布尔启动参数：`true` 生成 `--xxx`，`false` 生成 `--no-xxx`，`null` 从已组装配置中删除。不是所有参数都有反向开关。嵌套示例：`--set cloud.args.additional-config.enable_cpu_binding=false`。
- 权重：`--set edge.model=/path/to/model` 或 `--set cloud.model=/path/to/model`。并行和选卡使用专用选项或 `cloud.tp`、`cloud.dp`、`cloud.devices`，不要直接改受管的 `args.tensor-parallel-size` 或 `env.ASCEND_RT_VISIBLE_DEVICES`。
- 旧版 `--env`、`--profile`、YAML 模型配方、`instances.*`、`common.*`、`ucx.*` 均不再使用。不要建议恢复手写 `env.yaml`。

## 5. 常见问题与证据

- **探测到多块网卡或映射缺失**：先核对 `ip -br -4 addr` 和 `rdma link show`。`--transport-ip` 选数据面，`--management-ip` 选管理面，`--rdma DEVICE:PORT` 选 RDMA 端口。没有自动映射时须同时指定传输 IP 和 RDMA 端口。不要把管理 IP 当扫描地址。
- **多个 UCX / jemalloc、目录权限不可信**：先看候选，核对实际使用的版本和所有者，再用 `--ucx-lib DIR` 或 `--jemalloc FILE` 明确选择。前者是包含 `libucp.so` 或 `libucp.so.0` 的目录，不是安装根目录。UCX 必需；未探测到 jemalloc 时不主动预加载。不要自动信任其他用户可写的库。
- **找不到模型**：探测只检查常用位置和 `config.json`，不会遍历整台服务器。默认路径不存在时按目录名匹配唯一候选；若路径或模型版本有歧义，核实后按角色指定。存在配置不等于权重齐全。
- **怎么看产物**：默认输出到 `dist/` 下带时间戳的目录；`-o` 精确指定目录，不清理旧文件。`manifest.yaml` 记录源码、能力及本机探测快照，`resolved.yaml` 记录生成时参数，动态 `--role` 生成 `start_edge.sh` + `topology_edge.yaml` 或对应 cloud 文件，脚本和拓扑放一起。静态及旧 `--dynamic` 使用 `topology.yaml`。分享前脱敏，不放凭据。
- **如何判断是否成功**：区分代码核对、本地模拟、真机实证。基线版本曾在模拟双容器数据上验证四模型 × 两目标版本 × 两角色 × 两种动态模式共 32 组生成与拓扑解析；不等于已在 194/195 真机通过 probe 或推理。首次上机先看两端 `probe` 和 `inspect`，不要把历史手写脚本的结果当成本版验证。

## 6. 需要改代码时从哪里看

仓库内 `lwdctl/probe/` 负责采集事实；`environment.py` 消解本机候选，不再读取环境 YAML；`recipes/` 放模型默认参数；`hosts/` 仅供清单模式；`choices.py` 处理 CLI 覆盖和选卡；`cli.py` 组装启动配置；`topology.py` 编译拓扑；`versions.py` 读取 Git 与适配字段；`generate.py` 渲染脚本与快照。维护时保持探测和生成分离，不要把某台机器的用户目录写进通用逻辑。

给用户答复时，优先给出**在哪个容器执行、可直接复制的命令、预期产物、验证依据**。不确定的信息明确标为待确认，不要编造服务器现状、自动切换源码或把拟议功能当作现有命令。
