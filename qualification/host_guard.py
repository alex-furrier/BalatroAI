"""macOS resource readings shared with the historical experiment guard."""

import ctypes
import subprocess
import sys


class RUsageV0(ctypes.Structure):
    # macOS SDK sys/resource.h: struct rusage_info_v0.
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user",
            "system",
            "idle",
            "interrupt",
            "pageins",
            "wired",
            "resident",
            "footprint",
            "start",
            "exit",
        )
    ]


def physical_footprint(pid):
    if sys.platform != "darwin":
        return None
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.proc_pid_rusage.restype = ctypes.c_int
    usage = RUsageV0()
    return (
        int(usage.footprint)
        if lib.proc_pid_rusage(pid, 0, ctypes.byref(usage)) == 0
        else None
    )


def host_state():
    """macOS pressure (1 normal) and NSProcessInfo thermal state (0..3)."""
    if sys.platform != "darwin":
        return 1, 0
    pressure = int(
        subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
        )
    )
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    lookup = objc.objc_getClass
    lookup.argtypes, lookup.restype = [ctypes.c_char_p], ctypes.c_void_p
    sel = objc.sel_registerName
    sel.argtypes, sel.restype = [ctypes.c_char_p], ctypes.c_void_p
    send = objc.objc_msgSend
    send.argtypes, send.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_void_p
    info = send(lookup(b"NSProcessInfo"), sel(b"processInfo"))
    if not info:
        raise RuntimeError("unable to read macOS process info")
    send.restype = ctypes.c_long
    return pressure, int(send(info, sel(b"thermalState")))
