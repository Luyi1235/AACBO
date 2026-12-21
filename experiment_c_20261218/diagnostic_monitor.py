"""Read-only dashboard. Closing it does not stop RCAIDE."""
from datetime import timedelta
import os
import sys
import time
import psutil
from .diagnostics import OUT, STAGES, read

NAMES = {"health":"固定健康状态", "split":"等速拆段", "match":"等质量电池",
         "time":"时间加密", "grid":"网格加密", "climb":"等时爬升"}


def duration(seconds):
    return str(timedelta(seconds=max(0, int(seconds))))


def report():
    if not (OUT/"status.json").exists():
        print("尚未启动。启动日志：", OUT.parent/"diag64_start.err")
        return True
    now = time.time()
    status = read(OUT/"status.json")
    jobs = read(OUT/"manifest.json")["jobs"]
    state = status["state"]
    if state == "running" and not psutil.pid_exists(status["pid"]):
        state = "stopped"
    done, errors, flags = [], [], []
    for j in jobs:
        uid = j["uid"]
        path = OUT/(uid+".json")
        if path.exists():
            row = read(path)
            done.append(row)
            if row["result"]["flags"]:
                flags.append(uid+": "+",".join(row["result"]["flags"]))
        elif (OUT/(uid+".error.json")).exists():
            errors.append(uid)
    n, total = len(done), len(jobs)
    feasible = sum(r["result"]["feasible"] for r in done)
    label = {"running":"运行中", "done":"已结束", "stopped":"异常停止，请查看日志"}[state]
    print("AACBO  |  Experiment C  ·  爬升策略与电池能量核查      ", time.strftime("%H:%M:%S"))
    print(f"{label}   [{'#'*(n//2)+'-'*((total+1)//2-n//2)}]  {n}/{total}  {n/total:.1%}")
    print(f"满足约束 {feasible}   违反约束 {n-feasible-len(flags)}   需核查 {len(flags)}   异常 {len(errors)}")
    counts = [f"{NAMES[k]} {sum(row['job']['stage']==k for row in done)}/{v}" for k,v in STAGES.items()]
    print("  |  ".join(counts[:3]))
    print("  |  ".join(counts[3:]))
    elapsed = status.get("ended",now)-status["started"]
    eta = duration(sum(r["seconds"] for r in done)*(total-n)/(2*n)) if n>=2 and state=="running" else "--"
    print(f"已用 {duration(elapsed)}   粗估剩余 {eta}（加密任务耗时不同）  主进程 {status['pid']}")
    for slot in range(2):
        path = OUT/f"worker{slot}.json"
        if path.exists():
            w = read(path)
            name = dict(loading="加载", solving="求解", check="暂停核查", error="异常", done="完成")[w["status"]]
            if w["status"] in ("loading","solving") and not psutil.pid_exists(w["pid"]):
                name = "已退出"
            print(f"CPU {w['cpu']:2}   PID {w['pid']:5}   {name}  {w['uid']:24}  {duration(now-w['since']) if name=='求解' else ''}")
    if done:
        print("\n最近写入                    储能差 kWh   端口 kWh   最低 SOC   耗时 s")
        for row in sorted(done,key=lambda r:r["started"]+r["seconds"])[-5:]:
            r = row["result"]
            print(f"{row['job']['uid']:27} {r['energy_kWh']:9.3f} {r['terminal_kWh']:10.3f}"
                  f" {r['min_soc']:10.2%} {row['seconds']:8.1f}")
    if flags:
        print("需核查：", "; ".join(flags))
    if errors:
        print("运行异常：", ", ".join(errors))
    if state == "stopped" or (OUT/"STOP").exists():
        print("已触发暂停，请查看 worker0.log、worker1.log 和启动日志 diag64_start.err")
    print("\n结果目录：", OUT)
    print("每 5 秒刷新，Ctrl+C 或关闭此窗口只退出监控。")
    return state != "running"


if __name__ == "__main__":
    try:
        while True:
            if "--once" not in sys.argv and sys.stdout.isatty():
                os.system("cls")
            if report() or "--once" in sys.argv:
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
