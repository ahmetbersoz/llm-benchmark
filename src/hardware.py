"""Collect machine + hardware information to tag each benchmark run.

Works on Windows Server and Linux. GPU detection relies on `nvidia-smi` being
on PATH; if it is not present (e.g. the CPU-only Xeon box) the GPU field is
reported as "None".
"""

import platform
import socket
import subprocess

import psutil


def get_gpu_info():
    """Return a list of "name, memory" strings for NVIDIA GPUs, or None.

    Uses nvidia-smi. Any failure (tool missing, no GPU, timeout) yields None
    so that CPU-only machines simply report no GPU.
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        lines = [ln.strip() for ln in out.decode("utf-8", "ignore").splitlines() if ln.strip()]
        return lines or None
    except Exception:
        return None


def get_hardware_info():
    """Return a dict describing the current machine."""
    vm = psutil.virtual_memory()
    gpus = get_gpu_info()
    return {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "os_version": platform.version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024 ** 3), 1),
        "gpu": gpus if gpus else "None",
    }
