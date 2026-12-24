"""Choose one allowed logical CPU per physical core on Windows or Linux."""
import os,sys,ctypes
from pathlib import Path

def physical():
    if sys.platform.startswith('linux'):
        selected={}
        for cpu in sorted(os.sched_getaffinity(0)):
            path=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            if not (path/'core_id').is_file():
                # Some VM images expose topology through procfs only.
                selected={}
                for raw in Path('/proc/cpuinfo').read_text().split('\n\n'):
                    f={k.strip():v.strip() for k,v in (row.split(':',1) for row in raw.splitlines() if ':' in row)}
                    if 'processor' not in f:continue
                    j=int(f['processor'])
                    if j not in os.sched_getaffinity(0):continue
                    if 'physical id' not in f or 'core id' not in f:return []
                    selected.setdefault((f['physical id'],f['core id']),j)
                return list(selected.values())
            key=((path/'physical_package_id').read_text().strip(),(path/'core_id').read_text().strip())
            selected.setdefault(key,cpu)
        return list(selected.values())
    if os.name=='nt':
        # GetLogicalProcessorInformation, one <=64-CPU processor group.
        word=ctypes.c_size_t
        api=ctypes.WinDLL('kernel32',use_last_error=True)
        class Record(ctypes.Structure):
            _fields_=[('affinity',word),('relationship',ctypes.c_int),('payload',ctypes.c_ulonglong*2)]
        size=ctypes.c_ulong(0)
        api.GetLogicalProcessorInformation(None,ctypes.byref(size))
        if not size.value:raise ctypes.WinError(ctypes.get_last_error())
        rows=(Record*(size.value//ctypes.sizeof(Record)))()
        if not api.GetLogicalProcessorInformation(rows,ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        pm=word();sm=word()
        if not api.GetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.byref(pm),ctypes.byref(sm)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [((r.affinity&pm.value)&-(r.affinity&pm.value)).bit_length()-1
                for r in rows if r.relationship==0 and r.affinity&pm.value]
    return []

def restrict(selected):
    # Restrict entire process tree to exactly this set, via inheritance at spawn.
    if os.name=='nt':
        api=ctypes.WinDLL('kernel32',use_last_error=True)
        mask=sum(1<<k for k in selected)
        if not api.SetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.c_size_t(mask)):
            raise ctypes.WinError(ctypes.get_last_error())
    else:os.sched_setaffinity(0,set(selected))
