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
    fig = plt.figure(figsize=(5.05, 4.05))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(0, 102))
    ax.axis("off")
    ink, teal, warm = "#223847", "#125770", "#9d4c28"

    def label(x, y, value, *, size=8.3, color=ink, bold=False, align="left"):
        ax.text(x, y, value, fontsize=size, color=color, ha=align, va="center",
                fontweight="bold" if bold else "normal")

    def heading(y, letter, value):
        label(1, y, letter, size=11, color=teal, bold=True)
        label(6, y, value, size=10.5, bold=True)

    heading(98, "a", "Paired N2 recordings")
    for y, name, interval, count in [
            (88, "SHHS", "Median 5.20 years", "2,197 participants"),
            (79, "Sleep Cassette", "Adjacent nights", "43 participants")]:
        label(6, y, name, bold=True)
        ax.plot([38, 74], [y-1.5]*2, lw=1.1, color=teal, marker="o", ms=4)
        label(56, y+2.0, interval, align="center")
        label(97, y, count, align="right")

    ax.plot([1, 99], [73]*2, color="#c8d8dc", lw=.8)
    heading(68, "b", "From band envelopes to epoch covariance")
    label(5, 60, "Averaging window", bold=True)
    # Each row spans one second of the same schematic amplitude envelope.
    t = np.linspace(0, 1, 181)
    envelope = 1.2 + .55*np.sin(2*np.pi*t) + .32*np.cos(6*np.pi*t)
    for y, seconds in zip([53, 46, 39, 32], [.1, .2, .5, 1.0]):
        primary = seconds == .2
        color = warm if primary else teal
        label(5, y, f"{seconds:.1f} s", color=color, bold=primary)
        for edge in np.linspace(17, 39, round(1/seconds)+1):
            ax.plot([edge]*2, [y-1.5, y+1.5], color=color, alpha=.55, lw=.7)
        ax.plot(17+22*t, y-1.5+envelope, color=color, lw=.9)
        ax.plot([17, 39], [y-1.5]*2, color=color, lw=.7)
        if primary:
            label(40, y, "Primary", color=warm, bold=True)
    ax.annotate("", xy=(58, 45), xytext=(53, 45),
                arrowprops=dict(arrowstyle="->", color=ink, lw=1))
    for x, diagonal, name in [(60, False, "Full"), (82, True, "Diagonal")]:
        label(x+7.8, 59, name, bold=True, align="center")
        step = 2.6
        row_height = step * (5.05 / 100) / (4.05 / 102)
        for i in range(6):
            for j in range(6):
                fill = teal if i == j else ("#f1f4f5" if diagonal else "#8cbac6")
                ax.add_patch(Rectangle((x+j*step, 56-(i+1)*row_height), step, row_height,
                                       facecolor=fill, edgecolor="white", lw=.55))
    label(79, 32, "6 × 6 matrices", align="center")

    ax.plot([1, 99], [26]*2, color="#c8d8dc", lw=.8)
    heading(21, "c", "Within-age retrieval")
    label(6, 14, "Query night")
    label(43, 14, "Candidates by increasing distance")
    for x, marker, color in [(15, "D", warm), (49, "o", teal),
                             (65, "D", warm), (81, "s", teal)]:
        ax.plot(x, 7.5, marker=marker, ms=7, color=color, linestyle="none")
    ax.annotate("", xy=(40, 7.5), xytext=(23, 7.5),
                arrowprops=dict(arrowstyle="->", color=ink, lw=1))
    for x, rank in [(49, "1"), (65, "2"), (81, "3")]:
        label(x, 2.6, rank, align="center")
    label(91, 7.5, "…")
    save(fig, "n2_study_design")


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
    w=pd.read_csv(R/'n2_window_summary.csv').set_index('ms')
    e=pd.read_csv(R/'n2_envelope_contrasts.csv').set_index('contrast')
    aligned=e.loc['six_gain','pp']; shifted=e.loc['shift_gain','pp']
    gain02=w.loc[200,'gain']; gain10=w.loc[1000,'gain']
    fig=plt.figure(figsize=(32.93/25.4,37.63/25.4))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    ink,teal,gray='#17394a','#17708c','#4a6472'
    # 标题与队列副标题
    ax.text(.5,.948,'LONGITUDINAL N2 EEG',fontsize=6.3,weight='bold',color=ink,ha='center',va='center')
    ax.text(.5,.890,'SHHS · 2,197 participants · 5.20-year follow-up',fontsize=3.6,color=gray,ha='center',va='center')
    # 图标行：EEG 波形 → 六频带网格
    ax.add_patch(FancyBboxPatch((.375,.818),.070,.042,boxstyle='round,pad=0.004,rounding_size=0.010',fc='none',ec=teal,lw=.8))
    t=np.linspace(0,1,40)
    ax.plot(.382+.056*t,.832+.010*np.sin(6*np.pi*t)+.006*np.cos(14*np.pi*t),color=teal,lw=.7)
    ax.plot([.505,.505],[.826,.854],color=teal,lw=.9)
    ax.add_patch(plt.Polygon([[.496,.833],[.514,.833],[.505,.817]],fc=teal,ec='none'))
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((.575+j*.020,.818+i*.014),.018,.012,fc='none',ec=teal,lw=.6))
    ax.text(.5,.770,'Six-band envelope covariance',fontsize=3.8,color='#1a9cb0',ha='center',va='center')
    ax.plot([.07,.93],[.722,.722],color='#d3dce0',lw=.8)
    # 区块一：跨频对齐对照
    ax.text(.07,.660,'CROSS-BAND ALIGNMENT',fontsize=5.4,weight='bold',color=ink,ha='left',va='center')
    ax.text(.07,.596,'Aligned',fontsize=4.6,color=ink,ha='left',va='center')
    ax.text(.93,.596,f'+{aligned:.2f} pp',fontsize=5.4,weight='bold',color=ink,ha='right',va='center')
    ax.add_patch(Rectangle((.07,.550),.86,.016,fc=teal,ec='none'))
    ax.text(.07,.494,'Shifted control',fontsize=4.6,color=ink,ha='left',va='center')
    ax.text(.93,.494,f'+{shifted:.2f} pp',fontsize=5.4,weight='bold',color=ink,ha='right',va='center')
    ax.plot([.07,.93],[.398,.398],color='#d3dce0',lw=.8)
    # 区块二：时间平均
    ax.text(.07,.334,'TEMPORAL AVERAGING',fontsize=5.4,weight='bold',color=ink,ha='left',va='center')
    ax.text(.07,.266,'0.2 s',fontsize=4.6,color=ink,ha='left',va='center')
    ax.text(.93,.266,f'{gain02:.2f} pp',fontsize=5.4,weight='bold',color=ink,ha='right',va='center')
    ax.text(.07,.196,'1.0 s',fontsize=4.6,color=ink,ha='left',va='center')
    ax.text(.93,.196,f'{gain10:.2f} pp',fontsize=5.4,weight='bold',color=ink,ha='right',va='center')
    ax.text(.07,.118,'Covariance gain in SHHS',fontsize=3.4,color=gray,ha='left',va='center')
    save(fig,'Graphical_Abstract_Tan')

def cross_windows():
    a=pd.read_csv(R/'n2_window_summary.csv')
    a=a.rename(columns=lambda c:c.replace('full_change','dfull').replace('gain_change','dgain'))
    t=pd.read_csv(R/'sleepedf_windows.csv').query("condition=='new100'")
    fig,axs=plt.subplots(1,2,figsize=(5.05,3.9),sharey=True)
    fig.subplots_adjust(left=.37,right=.975,top=.86,bottom=.17,wspace=.12)
    for ax,key,title in zip(axs,['dfull','dgain'],['a   Full retrieval','b   Covariance gain']):
        ax.axvline(0,color='#657885',ls='--',lw=.9)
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
    for y,label in zip([7,4,1],['SHHS\nC4/A1','Sleep Cassette\nFpz–Cz','Sleep Cassette\nPz–Oz']):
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
    forest("n2_timing",["Six bands, aligned","Five bands, aligned","Four bands, 0.5–16 Hz",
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
    labels=[lead[3:].replace('-','–')+'  |  '+cond for lead in ['SC_Fpz-Cz','SC_Pz-Oz'] for cond in ['100, original','100, 20 draws','200, all selected']]
    forest('n2_external_sampling',labels,e.gain,e.lo,e.hi,(-4,72))


if __name__=="__main__":
    main()
