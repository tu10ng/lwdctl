from .common import runtime

MANAGEMENT = True


def recipe(centralized: bool, nic: str, ip: str) -> dict:
    common = runtime()
    common["model"] = "/weight/Qwen3.6-27B"
    common["env"].update(
        {
            "VLLM_LOGGING_LEVEL": "INFO",
            "VLLM_ENGINE_READY_TIMEOUT_S": 3600,
        }
    )
    common["env"].update(
        {
            "HCCL_IF_IP": ip,
            "GLOO_SOCKET_IFNAME": nic,
            "TP_SOCKET_IFNAME": nic,
            "HCCL_SOCKET_IFNAME": nic,
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "HCCL_OP_EXPANSION_MODE": "AIV",
            "HCCL_BUFFSIZE": 1024,
            "OMP_PROC_BIND": "false",
            "OMP_NUM_THREADS": 1,
            "TASK_QUEUE_ENABLE": 1,
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_ASCEND_ENABLE_PREFETCH_MLP": 1,
            "VLLM_ASCEND_ENABLE_DENSE_OPTIMIZE": 1,
            "VLLM_ASCEND_ENABLE_NZ": 1,
            "VLLM_ASCEND_ENABLE_FUSED_MC2": 1,
            "VLLM_ASCEND_GDN_FAST_PATH": 1,
            "VLLM_ASCEND_GDN_MAX_PADDING_RATIO": "2.0",
            "VLLM_ASCEND_GDN_MAX_H_OVERALLOC_RATIO": "2.0",
        }
    )
    common["args"].update(
        {
            "master-port": 29601,
            "served-model-name": "qwen3.6",
            "max-model-len": 262144,
            "max-num-seqs": 150,
            "async-scheduling": True,
            "mm-processor-cache-type": "shm",
            "mm-processor-cache-gb": 0,
            "additional-config": {"enable_cpu_binding": True},
        }
    )

    cloud = {
        "tp": 4,
        "dp": 1,
        "devices": "0,1,2,3",
        "args": {
            "port": 9726,
            "gpu-memory-utilization": 0.92,
            "speculative-config": {
                "method": "qwen3_5_mtp",
                "num_speculative_tokens": 3,
            },
            "compilation-config": {
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": list(range(8, 401, 8)),
            },
        },
    }
    if centralized:
        return {"common": common, "cloud": cloud}

    common["env"]["VLLM_LWD_LOG_LEVEL"] = "INFO"
    edge = {
        "args": {
            "port": 9725,
            "gpu-memory-utilization": 0.95,
            "compilation-config": {"cudagraph_mode": "NONE"},
        },
    }
    return {"common": common, "cloud": cloud, "edge": edge}
