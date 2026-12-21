"""Read-only dashboard. Closing it does not stop RCAIDE."""
from datetime import timedelta
import os
import sys
import time
import psutil
from .space_run import OUT, STAGES, read

NAMES = {"shape":"几何响应", "limits":"飞行边界", "joint":"联合抽样", "mesh":"网格加密"}


def duration(seconds):
    return str(timedelta(seconds=max(0, int(seconds))))


def report():
    if not (OUT/"status.json").exists():
        print("尚未启动。启动日志：", OUT.parent/"space96_start.err")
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
    print("AACBO  |  Experiment C  ·  九变量设计空间验证      ", time.strftime("%H:%M:%S"))
    print(f"{label}   [{'#'*(n//2)+'-'*((total+1)//2-n//2)}]  {n}/{total}  {n/total:.1%}")
    print(f"满足约束 {feasible}   违反约束 {n-feasible-len(flags)}   需核查 {len(flags)}   异常 {len(errors)}")
    counts = [f"{NAMES[k]} {sum(row['job']['stage']==k for row in done)}/{v}" for k,v in STAGES.items()]
    print("  |  ".join(counts))
    for d in ("nmc","lfp"):
        joint = [r["result"] for r in done if r["job"]["stage"]=="joint" and r["job"]["chem"]==d]
        print(f"联合样本 {d.upper()}：可行 {sum(r['feasible'] for r in joint)}，"
              f"约束违反 {sum(bool(r['violations']) for r in joint)}，待核查 {sum(bool(r['flags']) for r in joint)}")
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
        print("\n最近写入                  任务电能 kWh   最低 SOC   耗时 s   状态")
        for row in sorted(done,key=lambda r:r["started"]+r["seconds"])[-5:]:
            r = row["result"]
            values = "       --         --" if r["flags"] else f"{r['objective_kWh']:9.3f} {r['min_soc']:10.2%}"
            print(f"{row['job']['uid']:26} {values} {row['seconds']:8.1f}   "
                  + (",".join(r["flags"] or r["violations"]) or "可行"))
    if flags:
        print("需核查：", "; ".join(flags))
    if errors:
        print("运行异常：", ", ".join(errors))
    if state == "stopped" or (OUT/"STOP").exists():
        print("已触发暂停，请查看 worker0.log、worker1.log 和启动日志 space96_start.err")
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
