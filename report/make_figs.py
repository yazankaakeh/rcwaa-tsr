import json, glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D="/home/claude/data"; O="/home/claude/report/fig"
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#666666",
 "axes.labelcolor":"#191919","xtick.color":"#666666","ytick.color":"#666666","font.family":"serif","pdf.fonttype":42})
GRAY="#9a9a9a"; C={"baseline_noaug":GRAY,"fixed_prob":"#257de0","augmix":"#f47230","rcwaa":"#00b894"}
NAME={"baseline_noaug":"Standard","fixed_prob":"Fixed-prob.","augmix":"AugMix","rcwaa":"RC-WAA (ours)",
      "abl_no_class":"− class","abl_no_adapt":"− feedback","abl_no_safeguard":"− safeguard"}
SHORT={"fixed_prob":"Fixed","rcwaa":"RC-WAA","abl_no_class":"− class","abl_no_adapt":"− feedback"}
T=json.load(open(f"{D}/results/phase7_test/per_run.json"))
# Fig 1: test bars
meths=["baseline_noaug","fixed_prob","augmix","rcwaa"]
mets=[("clean_accuracy","Clean"),("mean_corr_acc_seen","Seen\nsev. 1–3"),("mean_corr_acc_heldout","Held-out\nsev. 4–5")]
fig,ax=plt.subplots(figsize=(3.3,2.2)); w=0.2; x=np.arange(len(mets))
for i,m in enumerate(meths):
    v=np.array([[r["robust"][k] for k,_ in mets] for r in T[m]])*100
    ax.bar(x+(i-1.5)*w,v.mean(0),w*0.9,yerr=v.std(0,ddof=1),color=C[m],label=NAME[m],capsize=1.5,error_kw={"lw":0.6,"ecolor":"#333"})
ax.set_xticks(x,[l for _,l in mets]); ax.set_ylim(60,97); ax.set_ylabel("Test accuracy (%)")
ax.yaxis.grid(True,color="#e5e5e5",lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False,fontsize=6.5,ncol=4,loc="upper center",bbox_to_anchor=(0.5,1.15),columnspacing=0.8,handlelength=1)
fig.tight_layout(); fig.savefig(f"{O}/test_bars.pdf"); plt.close()
# Fig 2: per-seed held-out (stability)
order=["fixed_prob","rcwaa","abl_no_class","abl_no_adapt"]
fig,ax=plt.subplots(figsize=(3.3,1.8))
for i,m in enumerate(order):
    v=np.array([r["robust"]["mean_corr_acc_heldout"] for r in T[m]])*100
    seeds=[r["seed"] for r in T[m]]
    col=C.get(m,"#6a4ce2" if m=="abl_no_class" else "#9a9a9a")
    ax.scatter(np.full(3,i),v,s=22,color=col,edgecolor="white",lw=0.8,zorder=3)
    
    ax.hlines(v.mean(),i-0.22,i+0.22,color="#191919",lw=1)
ax.set_xticks(range(len(order)),[SHORT[m] for m in order]); ax.set_ylabel("Held-out corr. acc. (%)")
ax.yaxis.grid(True,color="#e5e5e5",lw=0.5); ax.set_axisbelow(True); ax.set_xlim(-0.5,len(order)-0.3)
fig.tight_layout(); fig.savefig(f"{O}/seed_stability.pdf"); plt.close()
# Fig 3: per-family held-out test
fams=["motion_blur","gaussian_noise","brightness","contrast"]
fig,ax=plt.subplots(figsize=(3.3,2.0)); x=np.arange(4)
for i,m in enumerate(meths):
    v=np.array([[r["robust"][f"{f}_acc_heldout"] for f in fams] for r in T[m]])*100
    ax.bar(x+(i-1.5)*w,v.mean(0),w*0.9,yerr=v.std(0,ddof=1),color=C[m],label=NAME[m],capsize=1.5,error_kw={"lw":0.6,"ecolor":"#333"})
ax.set_xticks(x,["Blur","Noise","Bright.","Contrast"]); ax.set_ylabel("Held-out test acc. (%)")
ax.set_ylim(0,100); ax.yaxis.grid(True,color="#e5e5e5",lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False,fontsize=6.5,ncol=4,loc="upper center",bbox_to_anchor=(0.5,1.17),columnspacing=0.8,handlelength=1)
fig.tight_layout(); fig.savefig(f"{O}/family_heldout.pdf"); plt.close()
# Fig 4: baseline weakness vs controller allocation
base=[np.array(json.load(open(f))["cell_error_seen"]) for f in glob.glob(f"{D}/runs/baseline_noaug/*/robust_val_best.json")]
E=np.mean([np.where(b<0,np.nan,b).mean(2) for b in base],0)*100
tr=np.load(glob.glob(f"{D}/runs/rcwaa/seed0*/policy_trace.npz")[0]); P=tr["P"]
fig,axs=plt.subplots(1,3,figsize=(6.9,2.3),gridspec_kw={"width_ratios":[1,1,1.4]})
im=axs[0].imshow(E,aspect="auto",cmap="Blues",vmin=0); axs[0].set_title("Baseline val error (%)",fontsize=8)
fig.colorbar(im,ax=axs[0],fraction=0.08,pad=0.03)
im=axs[1].imshow(P[-1],aspect="auto",cmap="Greens",vmin=0); axs[1].set_title("RC-WAA allocation $P_{k,c}$ (final)",fontsize=8)
fig.colorbar(im,ax=axs[1],fraction=0.08,pad=0.03)
for a in axs[:2]:
    a.set_xticks(range(4),["MB","GN","BR","CO"]); a.set_ylabel("class id"); a.set_yticks([0,10,20,30,42])
fam_share=P.sum(1)/P.sum((1,2))[:,None]
cols=["#257de0","#f47230","#00b894","#f2a600"]
for j,f in enumerate(["Motion blur","Gauss. noise","Brightness","Contrast"]):
    axs[2].plot(np.arange(1,len(P)+1),fam_share[:,j]*100,color=cols[j],lw=1.5,label=f)
axs[2].axhline(25,color="#9a9a9a",lw=0.8,ls="--"); axs[2].text(30,26,"fixed",fontsize=6,color="#666",ha="right")
axs[2].set_xlabel("epoch"); axs[2].set_ylabel("budget share (%)"); axs[2].set_title("Budget share per family (seed 0)",fontsize=8)
axs[2].legend(frameon=False,fontsize=6,loc="upper left",bbox_to_anchor=(1.0,1.0)); axs[2].yaxis.grid(True,color="#e5e5e5",lw=0.5)
fig.tight_layout(); fig.savefig(f"{O}/controller.pdf"); plt.close()
print("corr r(E,P)=",np.corrcoef(np.nan_to_num(E).ravel(),P[-1].ravel())[0,1].round(3))
print("final fam share",(fam_share[-1]*100).round(1),"P range",P[-1].min().round(3),P[-1].max().round(3))
