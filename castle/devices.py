"""Device selection shared by the optional PyTorch tools and the standard-library server."""

from .state import check

DEVICES = ("auto", "cuda", "mps", "cpu")


def available():
    try:
        import torch
    except (ImportError, OSError):
        return []
    devices = []
    for name, backend in (("cuda", torch.cuda), ("mps", torch.backends.mps)):
        try:
            if backend.is_available():
                devices.append(name)
        except (RuntimeError, OSError):
            continue
    return [*devices, "cpu"]


def resolve(request, *, inference=False, workers=1, devices=None):
    """Single-position latency and small MPS batches favor CPU on the supported network."""
    check(request in DEVICES, "计算设备须为 auto、cuda、mps 或 cpu。")
    if request == "cpu":
        return "cpu", None
    devices = available() if devices is None else devices
    if request == "auto":
        if inference:
            return ("cuda" if workers > 1 and "cuda" in devices else "cpu"), None
        return (devices[0] if devices else "cpu"), None
    if request not in devices:
        return "cpu", f"{request.upper()} 不可用，已改用 CPU。"
    return request, None


def fallback(device, exc):
    return f"{device.upper()} 执行失败，已切换到 CPU。{str(exc).splitlines()[0][:140] if str(exc) else type(exc).__name__}"
