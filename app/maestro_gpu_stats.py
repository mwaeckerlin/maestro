"""Every value of the GPU in the statistics of the SYSTEM panel, each read on its own.

Upstream's services/live_stats.py and shared/utils/stats.py read the
utilisation and the memory of GPU 0 through NVML in one try, so one query NVML
refuses drops every value: NVML of the NVIDIA GB10, whose GPU uses the memory
of the system, refuses the memory query with NVMLError_NotSupported, and the
panel showed «No NVIDIA GPU detected» while the GPU computed. Here each query
stands on its own and a refused query loses only its own value. Where NVML
refuses the memory, the memory comes from CUDA (torch.cuda.mem_get_info), or,
where CUDA gives none, from the memory of the system that upstream's
statistics report beside it.
"""
import functools
import sys

GIB = 1024 ** 3

_nvml = {}


def _nvml_module():
    """pynvml after nvmlInit, once per process; None where it is missing or NVML does not start."""
    if "module" not in _nvml:
        try:
            import pynvml
            pynvml.nvmlInit()
        except Exception:
            pynvml = None
        _nvml["module"] = pynvml
    return _nvml["module"]


def _query(read):
    """The value of one query, or None where it raises, such as NVMLError_NotSupported."""
    try:
        return read()
    except Exception:
        return None


def _cuda_memory():
    """(used, total) in GiB of CUDA device 0, or None.

    Only from the torch the engine loaded and only where CUDA runs already, so
    the statistics create no CUDA context of their own.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    free_total = _query(lambda: torch.cuda.mem_get_info(0) if torch.cuda.is_initialized() else None)
    if free_total is None:
        return None
    free, total = free_total
    return (total - free) / GIB, total / GIB


def _figures(used, total, source, percent=None):
    """The memory of the GPU in GiB, with its percentage used."""
    if percent is None:
        percent = used / total * 100 if total else 0.0
    return {"used": used, "total": total, "percent": percent, "source": source}


def read(system=None):
    """Each value of GPU 0 that NVML gives, None for a refused one; None where NVML gives no handle of GPU 0.

    system is (used, total, percent) of the memory of the system, in GiB, or
    None; the memory of the result has the source "nvml", "cuda" or "system".
    """
    nvml = _nvml_module()
    handle = _query(lambda: nvml.nvmlDeviceGetHandleByIndex(0)) if nvml is not None else None
    if handle is None:
        return None
    memory = _query(lambda: nvml.nvmlDeviceGetMemoryInfo(handle))
    if memory is not None:
        memory = _figures(memory.used / GIB, memory.total / GIB, "nvml")
    elif (cuda := _cuda_memory()) is not None:
        memory = _figures(*cuda, "cuda")
    elif system is not None:
        used, total, percent = system
        memory = _figures(used, total, "system", percent)
    return {
        "percent": _query(lambda: float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)),
        "temperature_c": _query(lambda: int(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))),
        "power_w": _query(lambda: round(nvml.nvmlDeviceGetPowerUsage(handle) / 1000, 1)),
        "memory": memory,
    }


def live(reported, ram):
    """The gpu entry of services.live_stats with every value NVML gives, and the shared memory where it refuses its own.

    reported is upstream's gpu entry and ram upstream's ram entry. Where NVML
    refuses the memory, vram_used_gb, vram_total_gb and vram_percent stay as
    upstream reports them, 0, because the performance plan of a job and the
    interface read them as the memory of the GPU itself; shared_memory carries
    the memory instead.
    """
    system = (ram["used_gb"], ram["total_gb"], ram.get("percent")) if ram.get("total_gb") else None
    values = read(system)
    if values is None:
        return reported
    entry = dict(reported, available=True, temperature_c=values["temperature_c"], power_w=values["power_w"])
    if values["percent"] is not None:
        entry["percent"] = entry["compute_percent"] = round(values["percent"], 1)
    memory = values["memory"]
    if memory is not None:
        used_gb, total_gb, percent = round(memory["used"], 2), round(memory["total"], 2), round(memory["percent"], 1)
        if memory["source"] == "nvml":
            entry.update(vram_used_gb=used_gb, vram_total_gb=total_gb, vram_percent=percent)
        else:
            entry["shared_memory"] = {"used_gb": used_gb, "total_gb": total_gb, "percent": percent,
                                      "source": memory["source"]}
    return entry


def every_value(get_live_stats):
    """upstream's get_live_stats, with the gpu entry of live."""
    @functools.wraps(get_live_stats)
    def live_stats():
        stats = get_live_stats()
        stats["gpu"] = live(stats.get("gpu") or {"available": False}, stats.get("ram") or {})
        return stats
    return live_stats


def classic(ram_used_gb, ram_total_gb, ram_percent):
    """gpu_percent, vram_percent, vram_used_gb and vram_total_gb of shared/utils/stats.py, 0 for a value no one gives."""
    values = read((ram_used_gb, ram_total_gb, ram_percent) if ram_total_gb else None)
    if values is None or values["memory"] is None:
        return (values or {}).get("percent") or 0, 0, 0, 0
    memory = values["memory"]
    return values["percent"] or 0, memory["percent"], memory["used"], memory["total"]
