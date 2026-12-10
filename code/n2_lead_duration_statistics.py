"""Score the locked candidate galleries and compare lead and duration conditions."""
import os
from concurrent.futures import ProcessPoolExecutor

from n2_age_matched import RESULTS
from n2_identification import airm_distances
from n2_lead_duration import DRAWS, FEATURE_KEYS
from n2_representation_comparison import ranks_and_probabilities
from n2_signal_qc import read_rows, write_rows
from n2_top1_bootstrap import bootstrap_means
import numpy as np
from scipy.spatial.distance import cdist


DIRECTIONS = ("forward", "reverse")


def score(job):
    groups, matrices, diagonals = job
    rates = np.empty((len(groups),2,2))  # participant, direction, full / diagonal
    for g in np.unique(groups):
        members = np.flatnonzero(groups==g)
        left, right = matrices[members,0], matrices[members,1]
        full_d = np.stack([airm_distances(x,right) for x in left])
        diag_d = cdist(diagonals[members,0],diagonals[members,1])
        for m, distances in enumerate((full_d,diag_d)):
            rates[members,0,m] = ranks_and_probabilities(distances)[1]
            rates[members,1,m] = ranks_and_probabilities(distances.T)[1]
    return rates


def paired_interval(differences, groups):
    bootstrap = sum(bootstrap_means(differences[groups==g],int(g))*np.sum(groups==g)
                    for g in np.unique(groups)) / len(groups)
    return tuple(np.percentile(bootstrap,[2.5,97.5]))


def duration_figure(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sorted([r for r in summary if r["lead"]=="C4/A1" and r["direction"]=="forward"],
                  key=lambda r:r["minutes"])
    x = np.array([r["minutes"] for r in rows])
    fig, axes = plt.subplots(1,2,figsize=(8.4,3.6),layout="constrained")
    for key, label, color, marker in [("full_pct","Full covariance","#20598b","o"),
                                      ("diagonal_pct","Diagonal only","#b35127","s")]:
        axes[0].plot(x,[r[key] for r in rows],label=label,color=color,marker=marker)
    axes[0].axhline(2,color="0.5",ls=":",lw=1,label="Chance (2%)")
    axes[0].set_ylabel("Top-1 identification (%)")
    axes[0].set_ylim(0, max(r["full_pct"] for r in rows)+6)
    axes[0].legend(frameon=False,fontsize=9)
    gain=np.array([r["gain_pp"] for r in rows])
    low=np.array([r["gain_ci_low_pp"] for r in rows])
    high=np.array([r["gain_ci_high_pp"] for r in rows])
    axes[1].errorbar(x,gain,yerr=[gain-low,high-gain],marker="o",color="#20598b",capsize=4)
    axes[1].set_ylabel("Full minus diagonal (percentage points)")
    axes[1].set_ylim(0,max(high)+2)
    for axis in axes:
        axis.set_xticks(x)
        axis.set_xlabel("Cumulative N2 per night (min)")
        axis.spines[["right","top"]].set_visible(False)
    folder = RESULTS.parent/"figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/"n2_duration_sensitivity.png",dpi=220)
    plt.close(fig)


def evaluate(paths, ids, groups, full_ref, diagonal_ref):
    pieces = {k:[] for k in FEATURE_KEYS}
    seen, visits = [], []
    for p in paths:
        with np.load(p) as z:
            seen.extend(z["ids"])
            visits.extend(z["visits"])
            for k in pieces:
                pieces[k].append(z[k])
    np.testing.assert_array_equal(seen,np.repeat(ids,2))
    np.testing.assert_array_equal(visits,np.tile([1,2],len(ids)))
    features = {k:np.concatenate(v).reshape(len(ids),2,*v[0].shape[1:]) for k,v in pieces.items()}
    base = score((groups,full_ref,diagonal_ref))
    c3 = score((groups,features["c3_full"],features["c3_diagonal"]))
    c3_psd=np.empty((len(ids),2))
    for g in np.unique(groups):
        members=np.flatnonzero(groups==g)
        s=features["c3_spectrum"][members]
        d=cdist(s[:,0],s[:,1],metric="cityblock")
        for direction,dist in enumerate((d,d.T)):
            c3_psd[members,direction]=ranks_and_probabilities(dist)[1]
    prior={(int(r["nsrrid"]),r["direction"]):r for r in read_rows(RESULTS/"n2_representation_by_person.csv")}
    for v,direction in enumerate(DIRECTIONS):
        for j,key in enumerate(("full_top1_pct","diagonal_top1_pct")):
            np.testing.assert_allclose(base[:,v,j],[float(prior[s,direction][key]) for s in ids])
    jobs = ((groups,features["c4_short_full"][:,:,r,k],features["c4_short_diagonal"][:,:,r,k])
            for r in range(DRAWS) for k in range(2))
    with ProcessPoolExecutor(int(os.environ.get("N2_WORKERS",4))) as pool:
        # draw, duration, person, direction, method
        short = np.array(list(pool.map(score,jobs))).reshape(DRAWS,2,len(ids),2,2)
    conditions = [("C4/A1",25,short[:,0].mean(axis=0)), ("C4/A1",50,short[:,1].mean(axis=0)),
                  ("C4/A1",100,base), ("C3/A2",100,c3)]
    summary,contrasts,individuals,per_draw = [],[],[],[]
    for lead,minutes,values in conditions:
        for v,direction in enumerate(DIRECTIONS):
            full,diag=values[:,v].T
            gain=full-diag
            lo,hi=paired_interval(gain,groups)
            if minutes<100:
                psd=None
            elif lead=="C3/A2":
                psd=c3_psd[:,v]
            else:
                psd=np.array([float(prior[s,direction]["spectrum_top1_pct"]) for s in ids])
            summary.append(dict(lead=lead,minutes=minutes,direction=direction,participants=len(ids),
                                epoch_draws=DRAWS if minutes<100 else 1, full_pct=full.mean(),
                                diagonal_pct=diag.mean(),spectrum_pct="" if psd is None else psd.mean(),
                                gain_pp=gain.mean(),gain_ci_low_pp=lo,gain_ci_high_pp=hi))
            tests = {}
            if minutes<100:
                tests["full_minus_C4_100min_full"]=full-base[:,v,0]
                tests["gain_minus_C4_100min_gain"]=gain-(base[:,v,0]-base[:,v,1])
            if lead=="C3/A2":
                tests["gain_minus_C4_100min_gain"]=gain-(base[:,v,0]-base[:,v,1])
                tests["full_minus_C3_spectrum"]=full-psd
            for label,differences in tests.items():
                lower,upper=paired_interval(differences,groups)
                contrasts.append(dict(lead=lead,minutes=minutes,direction=direction,contrast=label,
                                      difference_pp=differences.mean(),ci95_low_pp=lower,ci95_high_pp=upper))
            for i,s in enumerate(ids):
                individuals.append(dict(nsrrid=s,age_low=groups[i],lead=lead,minutes=minutes,
                                        direction=direction,full_pct=full[i],diagonal_pct=diag[i],
                                        spectrum_pct="" if psd is None else psd[i]))
    for r in range(DRAWS):
        for k,minutes in enumerate((25,50)):
            for v,direction in enumerate(DIRECTIONS):
                f,d=short[r,k,:,v].mean(axis=0)
                per_draw.append(dict(draw=r+1,minutes=minutes,direction=direction,full_pct=f,
                                     diagonal_pct=d,gain_pp=f-d))
    write_rows(RESULTS/"n2_lead_duration_summary.csv",summary)
    write_rows(RESULTS/"n2_lead_duration_contrasts.csv",contrasts)
    write_rows(RESULTS/"n2_lead_duration_by_person.csv",individuals)
    write_rows(RESULTS/"n2_duration_by_draw.csv",per_draw)
    duration_figure(summary)
    for row in summary:
        print(row,flush=True)
