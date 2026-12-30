"""性能记录：各步耗时和进程的峰值内存。"""
import sys
import time
from contextlib import contextmanager


def peak_memory_bytes():
    """本进程到目前为止的最大内存占用。每张样品在单独的进程里跑，数值才互不影响。"""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        return int(c.PeakWorkingSetSize) if fn(k32.GetCurrentProcess(), ctypes.byref(c), c.cb) else 0
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


class Timer:
    """记录各步耗时。on_step 会在每一步开始时收到步骤名，界面用它显示进度。"""

    def __init__(self, on_step=None):
        self.steps = {}
        self.on_step = on_step

    @contextmanager
    def step(self, name):
        if self.on_step:
            self.on_step(name)
        t = time.perf_counter()
        try:
            yield
        finally:
            self.steps[name] = self.steps.get(name, 0.0) + time.perf_counter() - t

    @property
    def total(self):
        return sum(self.steps.values())
