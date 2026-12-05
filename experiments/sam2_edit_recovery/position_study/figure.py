"""Plot the four matched recovery worker configurations from the audited summary."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def draw(summary, out):
    rows = {(r["placement"], r["policy"]): r for r in summary["rows"] if r["cap_mib"] is None}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    groups = [("resident","djinn"), ("offloaded","djinn"), ("resident","native"), ("offloaded","native")]
    colors = ["#637387", "#007868"]
    for ax, title, metric, scale in zip(axes, ["Complete two-user workflow (s)", "Peak GPU allocation (MiB)"],
                                        ["median_complete_ms","peak_allocated_mib"], [0.001,1]):
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=14)
        for row, (placement, arm) in enumerate(groups):
            for i, policy in enumerate(("baseline","shared")):
                val=rows[placement,arm+"-"+policy][metric]*scale
                y=row+(i-0.5)*0.33
                ax.barh(y,val,height=0.26,color=colors[i])
                ax.annotate(f"{val:.2f}" if scale<1 else f"{val:,.0f}",(val,y),
                            xytext=(4,0),textcoords="offset points",va="center",fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dee3e7")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="both",length=0,labelsize=9)
        ax.set_xlim(0,ax.get_xlim()[1]*1.15)
    axes[0].set_yticks(range(4), ["Djinn · resident","Djinn · CPU offload","Native · resident","Native · CPU offload"])
    axes[0].invert_yaxis()
    fig.subplots_adjust(bottom=0.20,top=0.84,left=0.17,right=0.98,wspace=0.13)
    fig.legend([Line2D([0],[0],lw=7,color=c) for c in colors],
               ["Original recovery worker","Shared model positions"],ncol=2,
               loc="lower center",frameon=False,fontsize=10)
    fig.savefig(out,dpi=175,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    draw(json.loads(args.summary.read_text()),args.output)
