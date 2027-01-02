#!/usr/bin/env python3
"""Sample system MemAvailable and server VmHWM until stop_sampler appears."""
import json
import os
import sys
import time

pid = sys.argv[1]


def meminfo():
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        d[k] = int(v.split()[0])  # kB
    return d


def vmhwm(p):
    try:
        for line in open(f"/proc/{p}/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1])  # kB
    except OSError:
        pass
    return 0


base_avail = meminfo()["MemAvailable"]
min_avail = base_avail
peak_hwm = vmhwm(pid)
while not os.path.exists("stop_sampler"):
    m = meminfo()
    min_avail = min(min_avail, m["MemAvailable"])
    peak_hwm = max(peak_hwm, vmhwm(pid))
    time.sleep(0.25)
min_avail = min(min_avail, meminfo()["MemAvailable"])
print(json.dumps({
    "base_avail_kb": base_avail,
    "min_avail_kb": min_avail,
    "peak_system_mem_delta_mib": round((base_avail - min_avail) / 1024, 1),
    "peak_vmhwm_mib": round(peak_hwm / 1024, 1),
}, indent=2))
