"""Read only. The workers do not depend on this process."""
import os
import sys
import time
import psutil
from .c4_monitor import duration
from .c10_run import OUT,STOP,SEEDS,TOTAL,INIT,BUDGET,folder,METHODS,read,pilot


def report():
    if not (OUT/"status.json").exists():
        print("等待启动。若启动失败，请检查",OUT.parent/"complex10_start.err")
        return True
    st=read(OUT/"status.json")
    now=time.time()
    seed=st["seed"]
    root=folder(seed)
    state=st["state"]
    if state=="running" and (STOP.exists() or not psutil.pid_exists(st["pid"])):
        state="stopped"
    label=dict(running="运行中",done="全部完成",stopped="暂停或异常退出")[state]
    completed=len(st["completed"])
    init=[read(p)["row"] for p in sorted(root.glob("init_??.json"))]
    count=len(init)
    print("Experiment C  |  FLOPS Complex  |  10 组配对实验     ",time.strftime("%H:%M:%S"))
    print(f"{label}   已核验 {completed}/{len(SEEDS)} 组   当前第 {SEEDS.index(seed)+1} 组"
          f"   种子 {seed}   共享初始点 {len(init)}/{INIT}")
    print("算法        CPU    PID     预算   主动可行  无效   最佳可行 kWh   当前操作")
    for m in METHODS:
        f=root/f"trace_{m}.json"
        rows=read(f) if f.exists() else init
        count+=max(0,len(rows)-INIT)
        active=rows[INIT:]
        feas=[r["objective"] for r in rows if r["feasible"]]
        rate=f'{sum(r["feasible"] for r in active)}/{len(active)}' if active else "--"
        failures=sum(r["status"]!="complete" for r in rows)
        best=f"{min(feas):.4f}" if feas else "--"
        wfile=root/f"state_{m}.json"
        if not wfile.exists():
            print(m,"启动中")
            continue
        w=read(wfile)
        if "tail_count" in w:
            tail=[read(p)["row"] for p in sorted(root.glob("Random_??.json"))]
            count+=len(tail)-len(active)
            valid=[r["objective"] for r in init+tail if r["feasible"]]
            print(f"Random     续跑 CPU {w['tail_cpus']}  {len(tail)+INIT}/48  "
                  f"主动可行 {sum(r['feasible'] for r in tail)}/{len(tail)}  "
                  f"无效 {sum(r['status']!='complete' for r in tail)}  最佳 {min(valid):.4f}")
            continue
        phase=dict(loading="加载",waiting="等待初始点",selecting="选点",solving="仿真",
                   done="完成",stopped="停止",error="异常")[w["phase"]]
        if w["phase"] in ("solving","selecting"):
            phase+=f' #{w["step"]} ({duration(now-w["since"])})'
        print(f'{m:<10} {w["cpu"]:>4} {w["pid"]:>6}    {len(rows):>2}/{BUDGET}   {rate:>6}'
              f'    {failures:>2}   {best:>11}    {phase}')
    n=SEEDS.index(seed)*pilot.TOTAL+count
    elapsed=st.get("ended",now)-st["started"]
    eta=duration(elapsed*(TOTAL-n)/n) if n>INIT and state=="running" else "--"
    print(f"\n本组 {count}/{pilot.TOTAL}   实际 MDA 总计 {n}/{TOTAL} ({n/TOTAL:.1%})"
          f"   已用 {duration(elapsed)}   粗估剩余 {eta}")
    print("主动可行 = 初始点之后的可行数 / 已选点数；无效 = 求解未通过数。")
    if completed:
        print("\n已核验各组最佳可行电能 (kWh)：")
        print("种子    "+"".join(f"{m:>12}" for m in METHODS))
        for done in st["completed"]:
            summary=read(folder(done)/"verified.json")
            values=[summary[m]["best"] for m in METHODS]
            print(f"{done}  "+"".join(f"{v:12.4f}" if v is not None else "          --" for v in values))
    print("\n结果目录：",OUT)
    if state=="stopped":
        print("请保留检查点，查看该组的 .log 文件和 results/complex10_resume.err。")
    elif state=="running":
        print("每 5 秒刷新，关闭此窗口或按 Ctrl+C 只退出监控。")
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
