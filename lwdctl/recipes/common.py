"""Shared launch defaults. Each call returns fresh mutable settings."""


def runtime() -> dict:
    return {
        "env": {"VLLM_USE_V2_MODEL_RUNNER": 1},
        "args": {
            "host": "0.0.0.0",
            "pipeline-parallel-size": 1,
            "trust-remote-code": True,
            "max-num-batched-tokens": 8192,
            "enable-prefix-caching": False,
        },
    }


def deployment() -> dict:
    return {
        "scene": "lwd_cluster",
        "data_plane_host": {"deployment": "in_process"},
        "qos": {
            "data_plane": {"traffic_class": 108, "sl": 3},
            "ctrl_plane": {"dscp": 46},
        },
        "feature_ctrl": {"scramble": {"enable": False}},
    }


def ucx() -> dict:
    return {
        "env": {
            "UCX_IB_NUM_PATHS": 2,
            "UCX_MAX_RNDV_LANES": 2,
            "UCX_RNDV_THRESH": 512,
            "UCX_PROTO_ENABLE": "n",
            "UCX_RNDV_SCHEME": "put_zcopy",
            "UCX_TLS": "rc_verbs,tcp,self",
        }
    }
