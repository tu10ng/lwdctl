from .common import bundle, runtime


def recipe(centralized: bool) -> dict:
    common = runtime()
    common["model"] = "/weight/GLM-5.3-Flash-w8a8"
    common["defaults"] = {"VLLM_ENGINE_READY_TIMEOUT_S": 1800}
    common["env"].update(
        {
            "HCCL_OP_EXPANSION_MODE": "AIV",
            "HCCL_TRANSFER_TIMEOUT": 600,
            "HCCL_EXEC_TIMEOUT": 3600,
            "HCCL_CONNECT_TIMEOUT": 3600,
            "OMP_PROC_BIND": "false",
            "OMP_NUM_THREADS": 1,
            "HCCL_BUFFSIZE": 200,
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "TASK_QUEUE_ENABLE": 1,
        }
    )
    common["args"].update(
        {
            "safetensors-load-strategy": "prefetch",
            "async-scheduling": True,
            "seed": 1024,
            "enable-expert-parallel": True,
            "served-model-name": "glm53flash",
            "tool-call-parser": "glm47",
            "reasoning-parser": "glm47",
            "enable-auto-tool-choice": True,
            "max-num-seqs": 40,
            "max-model-len": 133100,
            "gpu-memory-utilization": 0.92,
            "quantization": "ascend",
            "kv-cache-dtype": "int8",
            "mamba-ssm-cache-dtype": "bfloat16",
            "limit-mm-per-prompt": {"image": 1, "video": 0},
            "compilation-config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "additional-config": {"multistream_overlap_shared_expert": True},
        }
    )

    cloud = {
        "args": {
            "speculative-config": {
                "num_speculative_tokens": 5,
                "method": "deepseek_mtp",
                "enforce_eager": False,
            }
        }
    }
    if centralized:
        common["env"].update({"GLOO_SOCKET_IFNAME": "@NIC_NAME"})
        cloud["defaults"] = {"API_PORT": 9725}
        cloud["env"] = {"ASCEND_RT_VISIBLE_DEVICES": "@CLOUD_DEVICES"}
        cloud["args"].update({"port": "@API_PORT"})
        return bundle(common, cloud, tp=16)

    common["defaults"].update(
        {"VLLM_LOGGING_LEVEL": "INFO", "VLLM_LWD_LOG_LEVEL": "INFO"}
    )
    common["env"].update({"GLOO_SOCKET_IFNAME": "lo"})
    common["args"].update({"master-port": 29998})
    cloud["args"].update({"port": 8998})
    edge = {
        "args": {
            "port": 9725,
            "api-server-count": 1,
            "compilation-config": {"cudagraph_mode": "NONE"},
        }
    }
    return bundle(common, cloud, tp=16, edge=edge)
