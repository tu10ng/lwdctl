from .common import bundle, runtime


def recipe(centralized: bool) -> dict:
    common = runtime()
    common["defaults"] = {
        "VLLM_LOGGING_LEVEL": "INFO",
        "VLLM_ENGINE_READY_TIMEOUT_S": 3600,
    }
    common["env"].update(
        {
            "GLOO_SOCKET_IFNAME": "@NIC_NAME",
            "TP_SOCKET_IFNAME": "@NIC_NAME",
            "HCCL_SOCKET_IFNAME": "@NIC_NAME",
            "HCCL_IF_IP": "@VLLM_HOST_IP",
        }
    )
    common["args"].update(
        {
            "port": 9725,
            "master-port": 29601,
            "served-model-name": "dsv41",
            "max-model-len": 1048576,
            "max-num-seqs": 128,
            "gpu-memory-utilization": 0.9,
            "block-size": 128,
            "tokenizer-mode": "deepseek_v41",
            "reasoning-parser": "deepseek_v41",
            "tool-call-parser": "deepseek_v41",
            "enable-auto-tool-choice": True,
            "safetensors-load-strategy": "lazy",
            "quantization": "ascend",
            "additional-config": {"enable_cpu_binding": True},
        }
    )

    cloud = {
        "model": "/home/nightshift/weights/DeepSeek-V4.1-Flash-1017-w4a8",
        "args": {
            "enable-expert-parallel": True,
            "model-loader-extra-config": {
                "enable_multithread_load": True,
                "num_threads": 128,
            },
            "speculative-config": {
                "method": "dspark",
                "num_speculative_tokens": 5,
                "enforce_eager": True,
            },
            "compilation-config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "additional-config": {
                "enable_flashcomm1": True,
                "enable_shared_expert_dp": True,
                "ascend_compilation_config": {
                    "enable_npugraph_ex": False,
                    "enable_static_kernel": False,
                },
            },
        },
    }
    if centralized:
        return bundle(common, cloud, tp=8)

    common["env"].update({"VLLM_LWD_LOG_LEVEL": "INFO"})
    edge = {
        "model": "/weight/DeepSeek-V4.1-Flash-1017-w4a8",
        "args": {"compilation-config": {"cudagraph_mode": "NONE"}},
    }
    return bundle(common, cloud, tp=8, edge=edge, management=True)


def configure_cloud(args: dict) -> None:
    if args["tensor-parallel-size"] not in (1, 2, 4, 8):
        raise ValueError("DSV4.1 cloud TP must be one of [1, 2, 4, 8]")
    if args["data-parallel-size"] > 1:
        args.setdefault("engram-config", {}).setdefault("dp_shared_memory", True)
