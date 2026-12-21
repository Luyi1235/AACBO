"""Read only local experiment checkpoints. Closing the console does not stop workers."""
from datetime import timedelta
import os
import sys
import time
import psutil
from .c4_run import OUT,STOP,INIT,BUDGET,METHODS,TOTAL,read,path


def duration(s):
    return str(timedelta(seconds=max(0,int(s))))


def report():
    if not (OUT/"status.json").exists():
        print("尚未启动。启动日志：",OUT.parent/"complex4_start.err")
        return True
    st=read(OUT/"status.json")
    now=time.time()
    state=st["state"]
    if state=="running" and (STOP.exists() or not psutil.pid_exists(st["pid"])):
        state="stopped"
    shared=[read(path("",i))["row"] for i in range(INIT) if path("",i).exists()]
    print("Experiment C  |  FLOPS Complex  |  任务电能最小化   ",time.strftime("%H:%M:%S"))
    print("状态：",dict(done="已完成",running="运行中",stopped="已暂停或异常退出")[state],
          "   共享初始点",len(shared),"/",INIT,"   主进程",st["pid"])
    print("算法       CPU    PID     已评估   可行  无效   最佳可行 kWh    当前操作")
    n=len(shared)
    left=0
    for m in METHODS:
        f=OUT/f"trace_{m}.json"
        rows=read(f) if f.exists() else shared
        n+=max(0,len(rows)-INIT)
        left=max(left,BUDGET-len(rows))
        feas=[r["objective"] for r in rows if r["feasible"]]
        invalid=sum(r["status"]!="complete" for r in rows)
        best=f"{min(feas):.4f}" if feas else "--"
        statefile=OUT/f"state_{m}.json"
        if not statefile.exists():
            print(m,"启动中")
            continue
        w=read(statefile)
        label=dict(loading="加载",waiting="等初始点",selecting="选点",solving="仿真",
                   stopped="停止",done="完成",error="异常")[w["phase"]]
        if w["phase"] in ("solving","selecting"):
            label+=f' #{w["step"]} ({duration(now-w["since"])})'
        print(f'{m:<10} {w["cpu"]:>3} {w["pid"]:>7}   {len(rows):>2}/{BUDGET}   '
              f'{len(feas):>3}   {invalid:>3}   {best:>11}     {label}')
    elapsed=st.get("ended",now)-st["started"]
    eta=duration(elapsed*left*4/n) if state=="running" and n>INIT else "--"
    print(f"\n实际 MDA 进度 {n}/{TOTAL} ({n/TOTAL:.1%})   已用 {duration(elapsed)}   粗估剩余 {eta}")
    print("每条轨迹都含共享初始点。无效指求解失败，违反物理约束另计。")
    print("结果目录：",OUT)
    if state=="stopped":
        print("请检查各算法 .log 文件和 results/complex4_start.err")
    elif state=="running":
        print("每 5 秒刷新。关闭监控或 Ctrl+C 不影响后台计算。")
    return state!="running"


if __name__=="__main__":
    try:
        while True:
            if "--once" not in sys.argv and sys.stdout.isatty():
                os.system("cls")
            if report() or "--once" in sys.argv:
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
