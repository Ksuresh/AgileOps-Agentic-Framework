"""Figure 5 v1.0: same values as v0.7/v0.8 (STUDY18, verified Study 18 report rev 1); re-laid out at print width 6.3 in,
fonts >= 8 pt, label overlap removed, Wilson intervals marked descriptive (arms evaluated on the same related variants)."""
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import sqrt
BLUE, ORANGE, GREY, INK = "#0072B2", "#E69F00", "#8A8F98", "#222222"
plt.rcParams.update({"svg.fonttype":"none","pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":"#888888",
  "axes.spines.top":False,"axes.spines.right":False})
STUDY18 = json.load(open("fig5_values.json"))
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*sqrt(p*(1-p)/n+z*z/(4*n*n)); return 100*(c-h)/d,100*(c+h)/d
fig,(a1,a2)=plt.subplots(2,1,figsize=(6.3,5.6),gridspec_kw={"height_ratios":[2.1,1]})
for i,(nm,k,n,calls,kind) in enumerate(STUDY18):
    y=len(STUDY18)-1-i; lo,hi=wilson(k,n); col={"det":GREY,"llm":BLUE,"gpt":ORANGE}[kind]
    a1.plot([lo,hi],[y,y],color=col,lw=2.2); a1.scatter(100*k/n,y,color=col,s=34,zorder=3)
    a1.text(70.6,y,f"{k}/{n}",va="center",fontsize=8.5)
a1.set_yticks(range(len(STUDY18))); a1.set_yticklabels([s[0] for s in STUDY18][::-1],fontsize=9)
a1.tick_params(axis="y",length=0)
bo=100*235/374
a1.axvline(bo,color="#555555",lw=0.9,ls=":")
a1.text(bo,len(STUDY18)-0.55,"best observed\n(playbook = fetch every tool)",fontsize=8,color="#555555",ha="center",va="bottom",bbox=dict(fc="white",ec="none",pad=1))
a1.set_xlim(40,70); a1.set_ylim(-0.6,len(STUDY18)+0.4)
a1.set_xlabel("O1-correct on clean variants (%); axis starts at 40%\nWilson 95% intervals, descriptive (arms share variants; GPT decided 365 of 374)",fontsize=8.5)
a1.set_title("(a) Accuracy by evidence-acquisition arm (v1.4 decides in every arm)",fontsize=9.5,x=-0.55,ha="left",pad=18)
q=[s for s in STUDY18 if s[4]=="llm"]
a2.barh([1,0],[q[0][3],q[1][3]],color=BLUE,height=0.55)
for y,s in zip([1,0],q): a2.text(s[3]+20,y,f"{s[3]:,} calls\n{s[1]}/{s[2]} correct",va="center",fontsize=8.5)
a2.set_yticks([1,0]); a2.set_yticklabels(["Qwen investigator, always on","AAF selective gate (Qwen)"],fontsize=9); a2.tick_params(axis="y",length=0)
a2.set_xlim(0,2000); a2.set_xlabel("Model calls (single-run equivalent)",fontsize=8.5)
a2.set_title("(b) Model calls of the two Qwen arms (selective gate: 56% fewer)",fontsize=9.5,x=-0.55,ha="left")
fig.subplots_adjust(left=0.36,right=0.86,top=0.89,bottom=0.09,hspace=0.75)
[fig.savefig("fig5_investigation."+e,dpi=300) for e in ("png","svg","pdf")]
print("ok")
