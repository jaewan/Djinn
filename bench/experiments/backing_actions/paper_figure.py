"""Draw the two frozen members of tight block zero from raw dispatch and placement timestamps."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

POLICIES = (("djinn-local","Local"),("djinn-joint","Eager joint"),("djinn-utility","Utility joint"))
PANELS = (("notice_park","A. Return announced"),("near_return","B. Early gallery return unannounced"))
JOBS = (("gallery-a","Gallery A"),("gallery-b","Gallery B"),("decode","Llama decode"),
        ("gallery-feedback","Feedback"),("gallery-refined","Refined"),("edit","SAM edit"),("track","SAM track"))
MS = 1_000_000


def draw(block, manifest, out):
    rows = json.loads(block.read_text())
    config = json.loads(manifest.read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.linewidth":.5})
    fig, axes = plt.subplots(2,3,figsize=(10.4,5.9),sharex=True,sharey=True)
    maximum = 1250
    for i,(pattern, label) in enumerate(PANELS):
        source = config["patterns"][pattern]
        for j,(arm, policy) in enumerate(POLICIES):
            ax = axes[i,j]
            case = rows["results"][arm][pattern]
            ax.set_axisbelow(True)
            ax.grid(axis="x",color="#d4d9dd",linewidth=.45)
            ax.tick_params(axis="y",length=0,pad=4)
            ax.tick_params(axis="x",length=2)
            ax.set_title(f"{label}\n{policy}" if j==0 else f"\n{policy}",loc="left",fontsize=9)
            if "setup_refusal" in case:
                ax.text(.5,.5,"Setup refused",ha="center",transform=ax.transAxes)
                continue
            origin = case["origin_ns"]
            for move in case["placement"]:
                start,end = [(move[k]-origin)/MS for k in ("started_ns","settled_ns")]
                y=7.55
                color="#695294" if move["source"]["placement"]=="gpu" else "#9f8cc0"
                ax.broken_barh([(start,max(.5,end-start))],(y-.23,.46),facecolors=color)
            if source.get("decode_notice_ms") is not None:
                notice = source["decode_notice_ms"]
                ax.scatter(notice,7.55,marker="v",s=20,color="#353d43",zorder=3)
            for idx,(key, text) in enumerate(JOBS):
                y=6-idx
                row=case["outcomes"][key]
                offer,due=row["offered_ns"]/MS,row["deadline_ns"]/MS
                ax.plot(due,y,"|",color="#1f2528",markersize=9,zorder=5)
                ax.plot(offer,y,"o",color="white",markeredgecolor="#4a5359",markersize=3,zorder=5)
                if row.get("dispatch_ns") is None:
                    ax.plot(due,y,"x",color="#b64529",zorder=6)
                    continue
                begin,end=row["dispatch_ns"]/MS,row["delivered_ns"]/MS
                good = row["status"]=="ok" and end<=due
                ax.plot([offer,begin],[y,y],color="#949da5",linewidth=1.35,solid_capstyle="butt")
                color = "#28796b" if good else "#b64529"
                ax.broken_barh([(begin,max(end-begin,.15))],(y-.17,.34),facecolors=color)
                ax.plot(end,y,".",color=color,markersize=2.4,zorder=6)
                if row["status"]!="ok":
                    ax.plot(end,y,"x",color="#b64529",markersize=4)
                maximum=max(maximum,end,due)
    for ax in axes.flat:
        ax.set_ylim(-.6,8.2)
        ax.set_yticks(list(range(7))+[7.55],labels=[label for _,label in reversed(JOBS)]+["Backing"])
        ax.set_xlim(0,maximum*1.02)
    for ax in axes[-1]: ax.set_xlabel("Milliseconds from episode start")
    fig.legend(handles=[
        Line2D([],[],marker="o",markerfacecolor="white",markeredgecolor="#4a5359",linestyle="none",label="Offer"),
        Line2D([],[],marker="|",color="#1f2528",linestyle="none",label="Deadline"),
        Line2D([],[],color="#949da5",label="Wait"),
        Patch(color="#28796b",label="On time"),Patch(color="#b64529",label="Late or refused"),
        Line2D([],[],marker="v",color="#353d43",linestyle="none",label="Decode notice"),
        Patch(color="#695294",label="Release"),Patch(color="#9f8cc0",label="Restore")
    ],loc="lower center",ncol=8,frameon=False,fontsize=7)
    fig.subplots_adjust(left=.09,right=.99,top=.92,bottom=.12,wspace=.1,hspace=.3)
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"),bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"),dpi=210,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("block","manifest","out"): parser.add_argument(k,type=Path)
    args=parser.parse_args()
    draw(args.block,args.manifest,args.out)
