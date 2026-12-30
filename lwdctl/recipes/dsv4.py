from .common import runtime


def recipe(centralized: bool, nic: str, ip: str) -> dict:
    common = runtime()
    common["model"] = "/weight/DeepSeek-V4-Flash-w8a8-mtp"
    common["env"].update(
        {
            "VLLM_LOGGING_LEVEL": "INFO",
            "VLLM_LWD_LOG_LEVEL": "INFO",
            "VLLM_ENGINE_READY_TIMEOUT_S": 1800,
        }
    )
    common["env"].update(
        {
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "ACL_OP_INIT_MODE": 1,
            "OMP_PROC_BIND": "false",
            "OMP_NUM_THREADS": 10,
            "USE_MULTI_GROUPS_KV_CACHE": 1,
            "TASK_QUEUE_ENABLE": 1,
            "HCCL_BUFFSIZE": 1024,
            "USE_MULTI_BLOCK_POOL": 1,
        }
    )
    common["args"].update(
        {
            "safetensors-load-strategy": "prefetch",
            "max-model-len": 133120,
            "served-model-name": "dsv4",
            "gpu-memory-utilization": 0.9,
            "max-num-seqs": 120,
            "quantization": "ascend",
            "block-size": 128,
            "enable-expert-parallel": True,
            "enable-chunked-prefill": True,
            "attention-config": {"indexer_kv_dtype": "int8"},
            "tokenizer-mode": "deepseek_v4",
            "reasoning-parser": "deepseek_v4",
            "async-scheduling": True,
            "tool-call-parser": "deepseek_v4",
            "enable-auto-tool-choice": True,
            "compilation-config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "additional-config": {
                "enable_cpu_binding": True,
                "ascend_compilation_config": {
                    "enable_npugraph_ex": False,
                    "enable_static_kernel": False,
                },
                "multistream_overlap_shared_expert": False,
            },
        }
    )

    cloud = {
        "tp": 8,
        "dp": 1,
        "env": {"HCCL_OP_EXPANSION_MODE": "AIV", "VLLM_ASCEND_ENABLE_FLASHCOMM1": 1},
        "args": {"speculative-config": {"num_speculative_tokens": 1, "method": "mtp"}},
    }
    if centralized:
        common["env"].update(
            {
                "GLOO_SOCKET_IFNAME": nic,
                "TP_SOCKET_IFNAME": nic,
                "HCCL_IF_IP": ip,
            }
        )
        common["args"].update({"port": 8765})
        return {"common": common, "cloud": cloud}

    common["sysctl"] = {
        "vm.swappiness": 0,
        "kernel.numa_balancing": 0,
        "kernel.sched_migration_cost_ns": 50000,
    }
    common["env"].update(
        {"GLOO_SOCKET_IFNAME": "lo", "VLLM_ASCEND_ENABLE_FLASHCOMM1": 1}
    )
    common["args"].update({"master-port": 29525})
    cloud["args"].update({"port": 7500})
    edge = {"env": {"VLLM_ASCEND_ENABLE_FLASHCOMM1": 0}, "args": {"port": 9725}}
    return {"common": common, "cloud": cloud, "edge": edge}
