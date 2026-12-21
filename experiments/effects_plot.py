"""Three prespecified controls plus the matched-mass diagnostic."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from examples.grid_v06 import OUT


def plot():
    scores = json.loads((OUT/"summary.json").read_text())
    names = ["within","all","grouped","terms"]
    labels = ["独立建模","全合并","固定分组","分项共享"]
    plt.rcParams["font.family"] = "Microsoft YaHei"
    fig,axes = plt.subplots(1,3,figsize=(11.2,3.6))
    for i,(ax,title,k,unit,fmt) in enumerate(zip(axes,
            ["整机能耗预测","首次找到网格最优","等质量切换预测"],
            ["mae","calls","switch_mae"],["MAE · kWh","平均调用次数","MAE · kWh"],[".3f",".2f",".4f"])):
        values = [scores[n][k] if i==2 else scores[n][k]["mean"] for n in names]
        ax.barh(range(4),values,height=.54,color=["#8597a6","#8597a6","#415b72","#007962"])
        ax.set_yticks(range(4),labels if i==0 else [""]*4)
        ax.invert_yaxis()
        ax.set_xlim(0,max(values)*1.36)
        for j,v in enumerate(values):
            ax.text(v+max(values)*.03,j,format(v,fmt),va="center",fontsize=10)
        ax.set_title(title,loc="left",pad=12,fontsize=13)
        ax.set_xlabel(unit,color="#435565")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.xaxis.grid(color="#e0e5e8")
        ax.set_axisbelow(True)
    fig.subplots_adjust(wspace=.18,left=.11,bottom=.26,right=.985,top=.84)
    fig.text(.11,.035,"RCAIDE Twin Otter  |  98、106 km  |  同物理特征与先验，三项均越低越好。右图为追加的 16 对留出验证。",fontsize=10)
    fig.savefig(OUT/"comparison.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plot()
