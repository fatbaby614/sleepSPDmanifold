"""Render manuscript figures from aggregate results and the archived SHHS ranks."""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FIG = ROOT / "figures"
PAPER = ROOT / "paper/MedicalBiologicalEngineeringComputing/manuscript/figures"
if (ROOT / "manuscript/main.tex").is_file():
    PAPER = ROOT / "manuscript/figures"
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / (name + ".svg"))
    fig.savefig(FIG / (name + ".pdf"))
    shutil.copyfile(FIG / (name + ".pdf"), PAPER / (name + ".pdf"))
    plt.close(fig)


def forest(name, labels, mean, low, high, limit):
    if name in ('n2_external','n2_timing'):
        if name=='n2_external':
            labels=['Fpz–Cz (43)','Pz–Oz (43)','Fpz–Cz, 50–69 (32)','C4/A1, 50–69 (1,329)']
        fig,ax=plt.subplots(figsize=(5.05,2.35),layout='constrained')
        ax.axvline(0,color='0.5',ls='--',lw=.9)
        for i,(v,l,h) in enumerate(zip(mean,low,high)):
            ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='o',capsize=3,color='#145974')
            ax.text(h+.6,i,f'{v:.2f}',va='center',fontsize=8)
        ax.set(ylim=(3.5,-.5),yticks=range(4),yticklabels=labels,xlim=(-3,max(high)*1.26),xlabel='Full minus diagonal rank-1 probability (pp)')
        save(fig,name)
        return
    fig, ax = plt.subplots(figsize=(6.25, 2.45), layout="constrained")
    ax.axvline(0, color="0.5", ls="--", lw=1)
    for i,(v,lo,hi) in enumerate(zip(mean,low,high)):
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="o",capsize=3,color="#145974")
        ax.text(limit[1],i,f"{v:.2f}  [{lo:.2f}, {hi:.2f}]",ha="right",va="center",fontsize=8)
    ax.set(ylim=(len(labels)-0.5,-0.5),yticks=range(len(labels)),yticklabels=labels,
           xlim=limit,xlabel="Full minus diagonal rank-1 probability (percentage points)")
    ax.set_xticks(np.arange(0,max(high)+2,5 if max(high)<20 else 10))
    save(fig,name)


def study_design():
    fig, axes = plt.subplots(2, 2, figsize=(5.05, 6.1))
    fig.subplots_adjust(left=.025, right=.98, bottom=.035, top=.988, wspace=.10, hspace=.14)
    ink, blue = "#203442", "#145974"

    def title(ax, letter, label):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(0, .96, letter, weight="bold", color=blue, va="top", fontsize=11)
        ax.text(.07, .96, label, weight="bold", color=ink, va="top", fontsize=9.5)

    def box(ax, x, y, w, h, label, fill="#edf3f5"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.009",
                                    facecolor=fill, edgecolor="#d5e0e4", lw=.7))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center", color=ink, fontsize=8)

    def arrow(ax, start, end, dashed=False):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(
            arrowstyle="-|>", color=ink, lw=.85, linestyle="--" if dashed else "-"))

    a, b, c, d = axes.ravel()
    title(a, "a", "Study cohorts")
    box(a, .04, .49, .92, .34,
        "SHHS  |  Median 5.20 years\n"
        "2,647 pairs → 2,217 with ≥200\n"
        "N2 epochs per night\n"
        "2,197 in 50-person galleries")
    box(a, .04, .11, .92, .27,
        "Sleep Cassette  |  Adjacent nights\n"
        "153 PSGs → 75 pairs → 43 eligible\n"
        "for 10-person galleries")

    title(b, "b", "Envelope extraction")
    box(b,.04,.71,.92,.14,"Screen both leads (30 s, N2)\nExtract one original lead")
    arrow(b,(.5,.71),(.5,.65))
    box(b,.04,.49,.92,.16,"Six bands → Hilbert envelopes\n0.5–4, 4–8, 8–12 Hz\n12–16, 16–30, 30–45 Hz")
    arrow(b,(.24,.49),(.24,.41))
    arrow(b,(.74,.49),(.74,.41))
    box(b,.015,.225,.36,.18,"Primary\n150 bins at 0.2 s")
    box(b,.405,.225,.58,.18,"Window length\n0.1, 0.2, 0.5, 1.0 s","#f8ede6")
    arrow(b,(.24,.22),(.24,.15))
    arrow(b,(.74,.22),(.74,.15))
    box(b,.04,.015,.92,.13,"Bin mean → add 1e−6 → log")

    title(c, "c", "Nightly covariance")
    box(c, .06, .70, .57, .12, "Centered log\nenvelopes")
    box(c, .71, .69, .28, .14, "Shift\nbands", "#f8ede6")
    arrow(c, (.63,.76),(.71,.76), dashed=True)
    arrow(c, (.85,.68),(.63,.57), dashed=True)
    arrow(c, (.34,.69),(.34,.61))
    box(c, .06, .49, .57, .12, "Regularized\ncovariance")
    arrow(c, (.33,.48),(.24,.44))
    arrow(c, (.47,.48),(.72,.44))
    for center, diagonal, label in [(.24,False,"Full covariance"),(.72,True,"Diagonal")]:
        step = .032
        for i in range(6):
            for j in range(6):
                color = blue if i == j else ("#eff2f3" if diagonal else "#90b6c4")
                c.add_patch(Rectangle((center+(j-3)*step,.43-(i+1)*step), step, step,
                                      facecolor=color, edgecolor="white", linewidth=.42))
        c.text(center,.208,label,ha="center",va="top",fontsize=8,color=ink)
        arrow(c, (center,.158),(center,.115))
    box(c,.035,.005,.93,.107,"Affine-invariant mean\nacross epochs")

    title(d, "d", "Within-age retrieval")
    box(d,.04,.65,.34,.17,"Baseline\nquery night")
    box(d,.50,.63,.46,.19,"Follow-up\nSelf + peers")
    arrow(d, (.22,.64),(.40,.54))
    arrow(d, (.72,.62),(.60,.54))
    box(d,.14,.36,.72,.17,"Rank by increasing\ndistance")
    arrow(d, (.50,.35),(.50,.27))
    box(d,.06,.085,.88,.17,"Expected rank-1 probability\nSHHS 50 | Sleep Cassette 10")
    save(fig,"n2_study_design")


def sensitivity(tab, ticks, xlabel, name):
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.75),layout="constrained")
    x=np.arange(len(ticks))
    for col,label,color,marker in [('full_pct','Full covariance','#145974','o'),('diag_pct','Diagonal','#a1542d','s')]:
        axes[0].plot(x,tab[col],label=label,color=color,marker=marker,lw=1.5,ms=4)
    axes[0].set(ylabel='Expected rank-1 probability (%)',ylim=(0,60))
    axes[0].legend(loc='lower left',frameon=False,fontsize=8)
    axes[1].axhline(0,color='0.55',lw=.8,ls='--')
    axes[1].errorbar(x,tab.gain,yerr=[tab.gain-tab.gain_lo,tab.gain_hi-tab.gain],fmt='o-',color='#145974',capsize=3,ms=4)
    axes[1].set(ylabel='Full minus diagonal (pp)',ylim=(min(-1,tab.gain_lo.min()-1),max(18,tab.gain_hi.max()+2)))
    for ax in axes:
        ax.set(xticks=x,xticklabels=ticks,xlabel=xlabel,xlim=(-.3,len(x)-.7))
        ax.grid(axis='y',lw=.4,color='#d9e2e5')
        ax.set_axisbelow(True)
    save(fig,name)

def graphic():
    t=pd.read_csv(R/'n2_envelope_contrasts.csv').set_index('contrast')
    e=pd.read_csv(R/'audit_n2_external.csv').query("lead=='SC_Fpz-Cz' and condition=='original100'").iloc[0]
    fig=plt.figure(figsize=(32.93/25.4,37.63/25.4))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    ax.text(.05,.93,'N2 EEG matching',fontsize=7.1,weight='bold',color='#17394a',va='center')
    ax.text(.05,.82,'Rank-1 gain (pp)',fontsize=6.6)
    for i,(label,v) in enumerate([('SHHS · aligned',t.loc['six_gain','pp']),('SHHS · shifted',t.loc['shift_gain','pp']),('Sleep Cassette · Fpz–Cz',e.gain)]):
        y=.70-.229*i
        ax.text(.05,y,label,fontsize=5.9,va='center')
        ax.barh(y-.085,v*.028,left=.05,height=.047,color='#145974' if i!=1 else '#a1542d')
        ax.text(.94,y-.085,f'{v:.2f}',ha='right',va='center',fontsize=6.3,weight='bold')
    ax.text(.05,.038,'50 / 10 candidates, respectively',fontsize=4.25)
    save(fig,'Graphical_Abstract_Tan')

def cross_windows():
    a=pd.read_csv(R/'n2_window_summary.csv')
    a=a.rename(columns=lambda c:c.replace('full_change','dfull').replace('gain_change','dgain'))
    t=pd.read_csv(R/'sleepedf_windows.csv').query("condition=='new100'")
    fig,axs=plt.subplots(1,2,figsize=(5.05,3.9),sharey=True)
    fig.subplots_adjust(left=.37,right=.975,top=.86,bottom=.17,wspace=.12)
    for ax,key,title in zip(axs,['dfull','dgain'],['a   Full retrieval','b   Covariance gain']):
        ax.axvline(0,color='#657885',ls='--',lw=.9)
        for y in [4]: ax.axhspan(y-1.5,y+1.5,color='#edf3f6',zorder=-2)
        for i,(tab,col,m) in enumerate(zip([a,t[t.lead=='SC_Fpz-Cz'],t[t.lead=='SC_Pz-Oz']],['#125577','#ad501b','#36755e'],['o','s','^'])):
            v=tab.set_index('ms').loc[[100,500,1000]]
            x=v[key].values
            ax.errorbar(x,[8-3*i,7-3*i,6-3*i],xerr=[x-v[key+'_lo'].values,v[key+'_hi'].values-x],fmt=m,color=col,ms=4,capsize=2,lw=1.2)
        ax.set(xlim=(-7,15),xticks=[-5,0,5,10,15],ylim=(-.6,8.6),xlabel='Δ vs 0.2 s (pp)')
        ax.set_title(title,loc='left',fontsize=10,weight='bold')
        ax.tick_params(axis='y',length=0)
        ax.spines['left'].set_visible(False)
        for y in [2.5,5.5]: ax.axhline(y,color='#c5d1d7',lw=.8)
    axs[0].set_yticks(range(8,-1,-1),['0.1 s','0.5 s','1.0 s']*3)
    for y,label in zip([7,4,1],['SHHS\nC4/A1','Sleep Cassette\nFpz–Cz (Sleep-EDF)','Sleep Cassette\nPz–Oz (Sleep-EDF)']):
        axs[0].text(-.37,y,label,ha='right',va='center',transform=axs[0].get_yaxis_transform(),weight='bold',fontsize=8.5)
    save(fig,'n2_cross_windows')

def long_controls():
    t=pd.read_csv(R/'long_controls_summary.csv').set_index('contrast')
    w=pd.read_csv(R/'n2_window_summary.csv').set_index('ms')
    e=pd.read_csv(R/'n2_envelope_contrasts.csv').set_index('contrast')
    fig=plt.figure(figsize=(5.05,5.3),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[1.2,1])
    a,b,c=fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])
    blue,orange='#125577','#ad501b'
    for ax,label in zip([a,b,c],['a   Alignment','b   Bin count','c   Paired contrasts']):
        ax.set_title(label,loc='left',weight='bold',fontsize=10)
        ax.set_axisbelow(True)
    for j,(name,color) in enumerate([('Aligned',blue),('Shifted',orange)]):
        x=np.arange(2)+(j-.5)*.32
        vals=[w.loc[k,['gain','gain_lo','gain_hi']].values for k in (200,1000)] if not j else [e.loc['shift_gain',['pp','lo','hi']].values,t.loc['shift1_gain'].values]
        y,l,h=np.array(vals).T
        a.errorbar(x,y,yerr=[y-l,h-y],color=color,fmt='os'[j],capsize=3,label=name)
        for xx,v,hh in zip(x,y,h):a.text(xx,hh+1,f'{v:.2f}',ha='center',fontsize=8)
    a.axhline(0,color='0.6',ls='--',lw=.8)
    a.set(xlim=(-.5,1.5),ylim=(-2,31),xticks=[0,1],xticklabels=['0.2 s','1.0 s'],ylabel='Covariance gain (pp)')
    a.legend(loc='upper left',ncol=2,columnspacing=.7,handlelength=1.2,fontsize=8,frameon=False)
    for j,(key,label,color) in enumerate([('full','Full',blue),('diag','Diagonal',orange)]):
        y=[w.loc[200,key+'_pct'],t.loc['thin_'+key,'estimate'],w.loc[1000,key+'_pct']]
        b.bar(np.arange(3)+(j-.5)*.36,y,.35,color=color,label=label)
    b.set(xticks=range(3),xticklabels=['0.2 s\n(150)','Thinned\n(30)','1.0 s\n(30)'],ylim=(0,70),ylabel='Rank-1 probability (%)')
    b.legend(ncol=2,columnspacing=.7,handlelength=1.2,fontsize=8,frameon=False,loc='upper left')
    c.axvline(0,color='0.5',ls='--',lw=.9)
    for i,k in enumerate(['alignment_change','thin_minus_short_gain','long_minus_thin_gain']):
        v,l,h=t.loc[k]
        c.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='o',capsize=3,color=blue)
        # c.text(11.8,i,f'{v:+.2f}  [{l:.2f}, {h:.2f}]',ha='right',va='center',fontsize=8)
    c.set(xlim=(-2,8),ylim=(2.5,-.5),yticks=range(3),yticklabels=['Alignment, 1.0 − 0.2 s','Gain, thin − 0.2 s','Gain, 1.0 s − thin'],xticks=[-2,0,2,4,6],xlabel='Paired difference (pp)')
    save(fig,'n2_long_controls')


def main():
    FIG.mkdir(exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    source=R/"n2_representation_by_person.csv"
    curve_file=R/"n2_retrieval_curve.csv"
    if source.exists():
        people=pd.read_csv(source).query("direction=='forward'")
        n=people.groupby("age_low").nsrrid.transform("size").to_numpy()
        rows=[]
        for method in ("full","diagonal","spectrum"):
            ranks=people[method+"_rank"].to_numpy()
            for k in range(1,11):
                prob=100*hypergeom.cdf(k-1,n-1,ranks-1,49)
                if k==1: np.testing.assert_allclose(prob,people[method+"_top1_pct"],atol=1e-9)
                rows.append((method,k,prob.mean()))
        pd.DataFrame(rows,columns=["method","rank","rate_pct"]).to_csv(curve_file,index=False)
    curves=pd.read_csv(curve_file)
    fig,ax=plt.subplots(figsize=(5.05,3.15),layout="constrained")
    for key,label,marker,color,style in [
        ("full","Full covariance","o","#145974","-"),
        ("diagonal","Diagonal","s","#a1542d","--"),
        ("spectrum","Spectrum","^","#655988","-."),
    ]:
        x=curves[curves.method==key]
        ax.plot(x["rank"],x.rate_pct,label=label,marker=marker,color=color,ms=3.6,ls=style)
        if key != "spectrum":
            first = x.loc[x["rank"] == 1,"rate_pct"].iat[0]
            ax.annotate(f"{first:.2f}%", (1,first), xytext=(-7,15), textcoords="offset points",
                        color=color, fontsize=8)
    ax.plot([1,10],[2,20],"--",color="0.5",label="Chance")
    ax.set(xlabel="Rank cutoff in a gallery of 50",ylabel="Expected top-j retrieval probability (%)",
           xticks=range(1,11),ylim=(0,100))
    ax.legend(frameon=False,ncol=2,columnspacing=.7,handlelength=1.2,fontsize=8,loc="upper left")
    save(fig,"n2_retrieval")
    x=pd.concat([pd.read_csv(R/"n2_envelope_contrasts.csv"),
                 pd.read_csv(R/"n2_four_band_contrasts.csv")]).set_index("contrast")
    x=x.loc[["six_gain","five_gain","four_gain","shift_gain"]]
    forest("n2_timing",["Six bands, aligned","Five bands, aligned","Four bands, ≤16 Hz",
                        "Six bands, shifted"],x.pp,x.lo,x.hi,(-2,34))
    x=pd.read_csv(R/"sleepedf_n2_summary.csv")
    forest("n2_external",["Sleep Cassette Fpz–Cz, n = 43","Sleep Cassette Pz–Oz, n = 43",
                          "Sleep Cassette Fpz–Cz, ages 50–69, n = 32","SHHS C4/A1, ages 50–69, n = 1,329"],
           x.gain_pp,x.ci_low,x.ci_high,(-3,70))
    study_design()
    cross_windows()
    long_controls()
    graphic()
    t=pd.read_csv(R/'n2_lead_duration_summary.csv').query("lead=='C4/A1' and direction=='forward'").sort_values('minutes')
    sensitivity(t.rename(columns={'diagonal_pct':'diag_pct','gain_pp':'gain','gain_ci_low_pp':'gain_lo','gain_ci_high_pp':'gain_hi'}),t.minutes,'Cumulative N2 per night (min)','duration')
    w=pd.read_csv(R/'n2_window_summary.csv').sort_values('ms')
    sensitivity(w,[f'{i/1000:.1f}' for i in w.ms],'Envelope averaging window (s)','n2_windows')
    e=pd.read_csv(R/'audit_n2_external.csv').set_index(['lead','condition'])
    order=[(lead,c) for lead in ['SC_Fpz-Cz','SC_Pz-Oz'] for c in ['original100','new100','all200']]
    e=e.loc[order]
    labels=[lead[3:]+'  |  '+cond for lead in ['SC_Fpz-Cz','SC_Pz-Oz'] for cond in ['100, original','100, 20 draws','200, all selected']]
    forest('n2_external_sampling',labels,e.gain,e.lo,e.hi,(-4,72))


if __name__=="__main__":
    main()
