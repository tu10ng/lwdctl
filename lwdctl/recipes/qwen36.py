from .common import bundle, runtime


def recipe(centralized: bool) -> dict:
    common = runtime()
    common["model"] = "/weight/Qwen3.6-27B"
    common["defaults"] = {
        "VLLM_LOGGING_LEVEL": "INFO",
        "VLLM_ENGINE_READY_TIMEOUT_S": 3600,
    }
    common["env"].update(
        {
            "HCCL_IF_IP": "@VLLM_HOST_IP",
            "GLOO_SOCKET_IFNAME": "@NIC_NAME",
            "TP_SOCKET_IFNAME": "@NIC_NAME",
            "HCCL_SOCKET_IFNAME": "@NIC_NAME",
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
        "defaults": {"CLOUD_DEVICES": "0,1,2,3", "API_PORT": 9726},
        "env": {"ASCEND_RT_VISIBLE_DEVICES": "@CLOUD_DEVICES"},
        "args": {
            "port": "@API_PORT",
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
        return bundle(common, cloud, tp=4)

    common["defaults"]["VLLM_LWD_LOG_LEVEL"] = "INFO"
    edge = {
        "defaults": {"API_PORT": 9725},
        "args": {
            "port": "@API_PORT",
            "gpu-memory-utilization": 0.95,
            "compilation-config": {"cudagraph_mode": "NONE"},
        },
    }
    return bundle(common, cloud, tp=4, edge=edge, management=True)
