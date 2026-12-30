# SPDX-License-Identifier: MIT
"""One persistent SDK handle. Exceptions stop the benchmark."""

import ctypes as ct
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from core import WIDTH, sha


def sdk_directory():
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
        raise OSError("This example requires Windows x64 and SDK 2.1")
    import winreg

    key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MemryX Installer_is1"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as h:
        if str(winreg.QueryValueEx(h, "DisplayVersion")[0]) not in ("2.1", "2.1.0"):
            raise OSError("Expected MemryX Windows SDK 2.1")
    return (Path(os.environ["ProgramFiles"]) / "MemryX" / "lib").resolve(strict=True)


def check(status):
    if status:
        reasons = {
            1: "argument",
            2: "chip identity or temperature",
            3: "readiness",
            4: "port layout",
            5: "SDK exception",
            6: "send",
            7: "receive",
            8: "non-finite scores",
        }
        raise RuntimeError(
            f"MX3 failed during {reasons.get(status, 'unknown operation')} ({status})"
        )


class Accelerator:
    """Supply a trusted DLL built locally from bridge.cpp and a matching DFP."""

    def __init__(self, bridge, dfp, expected):
        self.handle = ct.c_void_p()
        self.times_ms = []
        if sha(dfp) != expected.lower():
            raise ValueError("DFP SHA-256 mismatch")
        self.identity = {"bridge": sha(bridge), "dfp": sha(dfp)}
        sdk = sdk_directory()
        with os.add_dll_directory(str(sdk)):
            self.driver = ct.CDLL(str(sdk / "udriver.dll"))
            self.dll = ct.CDLL(str(bridge.resolve(strict=True)))
        self.dll.mx_open.argtypes = [ct.c_wchar_p, ct.POINTER(ct.c_void_p)]
        self.dll.mx_open.restype = ct.c_int
        vector = np.ctypeslib.ndpointer(
            dtype=np.float32, ndim=1, shape=(WIDTH,), flags=("ALIGNED", "C_CONTIGUOUS", "WRITEABLE")
        )
        self.dll.mx_frame.argtypes = [ct.c_void_p, vector, vector]
        self.dll.mx_frame.restype = ct.c_int
        self.dll.mx_close.argtypes = [ct.c_void_p]
        self.dll.mx_close.restype = None
        start = perf_counter()
        check(self.dll.mx_open(str(dfp.resolve(strict=True)), ct.byref(self.handle)))
        self.identity["open_ms"] = 1000 * (perf_counter() - start)
        if not self.handle:
            raise RuntimeError("Missing SDK handle")

    def __call__(self, x):
        if (
            not self.handle
            or x.shape != (WIDTH,)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid input or closed device")
        y = np.full(WIDTH, np.nan, np.float32)
        t = perf_counter()
        check(self.dll.mx_frame(self.handle, x, y))
        self.times_ms.append(1000 * (perf_counter() - t))
        return y

    def close(self):
        if self.handle:
            self.dll.mx_close(self.handle)
            self.handle = ct.c_void_p()
