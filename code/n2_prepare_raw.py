"""Build the SHHS inputs from EDF, Profusion and release 0.21.0 in a private run directory."""
import argparse, hashlib, shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree as ET
from n2_age_matched import RESULTS, process_night
from n2_signal_qc import count_from_edf, THRESHOLDS
import numpy as np
import pandas as pd
import pyedflib

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def paths(root,s,v):
    wave=f'shhs{v}'
    stem=f'{wave}-{s}'
    psg=root/'shhs/polysomnography'
    return (psg/'edfs'/wave/(stem+'.edf'),
            psg/'annotations-events-profusion'/wave/(stem+'-profusion.xml'))

def screen(job):
    root,s,v=job
    edf,xml=paths(root,s,v)
    doc=ET.parse(xml)
    stages=doc.findall('SleepStages/SleepStage')
    if not stages or doc.findtext('EpochLength')!='30': raise ValueError(xml)
    n=sum(int(t.text)==2 for t in stages)
    clean=count_from_edf(root/'shhs/polysomnography',s,v,n)
    return [s,v,n,clean,digest(xml),digest(edf)]

def convert(job):
    raw,stage,s,v,pre,post,test=job
    edf,xml=paths(raw,s,v)
    dest=paths(stage,s,v)[1]
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(xml,dest)
    y=np.array([int(k.text) for k in ET.parse(xml).findall('SleepStages/SleepStage')])
    signals={}
    meta={}
    with pyedflib.EdfReader(str(edf)) as e:
        labels=e.getSignalLabels()
        for key,aliases in [('EEG',{'EEG'}),('EEG2',{'EEG(SEC)','EEGSEC','EEG2'})]:
            ch,=[i for i,l in enumerate(labels) if ''.join(l.upper().split()) in aliases]
            fs=e.getSampleFrequency(ch)
            if fs not in (125,128) or e.getPhysicalDimension(ch).lower() not in ('uv','µv','μv'):
                raise ValueError(edf)
            fs=int(fs)
            x=e.readSignal(ch)
            n=len(x)//(30*fs)
            if n<len(y) and np.any(y[n:]==2): raise ValueError(edf)
            signals[key]=x[:n*30*fs].astype(np.float32).reshape(n,30*fs)
            meta[key]=dict(original_name=labels[ch],fs=fs)
    if signals['EEG'].shape!=signals['EEG2'].shape: raise ValueError(edf)
    target=stage/'shhs/handle'/f'shhs{v}'/(edf.stem+'.npz')
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.part.npz')
    np.savez_compressed(tmp,**signals,y=y,channel_info=meta)
    tmp.replace(target)
    if test:
        _,_,matrix,idx,_=process_night((stage,int(s),int(v),pre,post))
        np.savez(target.with_suffix('.check.npz'),matrix=matrix,indices=idx)
    return [s,v,fs,meta['EEG2']['original_name'],len(y),n]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--smoke',type=int,default=0)
    args=p.parse_args()
    root=args.raw
    stage=RESULTS.parent/'prepared'
    RESULTS.mkdir(exist_ok=True)
    if (RESULTS/'n2_200_nights.npz').exists(): raise RuntimeError('Use an empty run directory')
    def members(v):
        files=list((root/f'shhs/polysomnography/edfs/shhs{v}').glob('*.edf'))
        found={int(f.stem.split('-')[1]) for f in files}
        if len(found)!=len(files): raise ValueError('Duplicate EDF IDs')
        return found
    ids=sorted(members(1)&members(2))
    if len(ids)!=2647: raise ValueError(f'Expected 2647 paired recordings, got {len(ids)}')
    if args.smoke: ids=ids[:args.smoke]
    fname='shhs1-dataset-0.21.0.csv'
    a=pd.read_csv(root/'shhs/datasets'/fname,encoding='latin1',usecols=['nsrrid','age_s1','gender']).set_index('nsrrid',verify_integrity=True).loc[ids]
    if a.isna().any().any(): raise ValueError('Incomplete metadata')
    (stage/'shhs/datasets').mkdir(parents=True,exist_ok=True)
    a.to_csv(stage/'shhs/datasets'/fname)
    (stage/'_audit/out').mkdir(parents=True,exist_ok=True)
    a[['age_s1']].rename(columns={'age_s1':'age_1'}).to_csv(stage/'_audit/out/shhs_longitudinal_psg_pairs.csv')
    with ProcessPoolExecutor(args.workers) as pool:
        records=[]
        for i,row in enumerate(pool.map(screen,[(root,s,v) for s in ids for v in (1,2)]),1):
            records.append(row)
            if i%100==0: print(i,'screened',flush=True)
        manifest=pd.DataFrame(records,columns=['nsrrid','visit','before','after','xml_sha256','edf_sha256'])
        manifest.to_csv(RESULTS/'private_input_manifest.csv',index=False)
        q=pd.DataFrame(index=pd.Index(ids,name='nsrrid'))
        for v in (1,2):
            t=manifest[manifest.visit==v].set_index('nsrrid')
            for c in ['before','after']: q[f'shhs{v}_{c}']=t[c]
            q[f'shhs{v}_removed']=t.before-t.after
            q[f'shhs{v}_source']='edf_recount'
        for c in ('before','after'): q['pair_min_'+c]=q[['shhs1_'+c,'shhs2_'+c]].min(axis=1)
        q.to_csv(RESULTS/'n2_signal_qc_by_participant.csv')
        counts=q[['shhs1_before','shhs2_before','pair_min_before']].copy()
        counts.columns=['shhs1_n2_epochs','shhs2_n2_epochs','min_n2_epochs']
        counts.to_csv(RESULTS/'n2_epochs_by_participant.csv')
        n=len(q)
        tab=[]
        for k in range(int(q.pair_min_before.max())+2):
            pre=int((q.pair_min_before>=k).sum())
            post=int((q.pair_min_after>=k).sum())
            tab.append([k,k/2,n,pre,post,pre-post,100*pre/n,100*post/n,100*(pre-post)/n])
        df=pd.DataFrame(tab,columns=['min_epochs_per_night','minutes_per_night','total_pairs','before_pairs','after_pairs','lost_pairs','before_pct','after_pct','drop_percentage_points'])
        df[df.min_epochs_per_night.isin(THRESHOLDS)].round(3).to_csv(RESULTS/'n2_signal_qc_thresholds.csv',index=False)
        df[['min_epochs_per_night','total_pairs','before_pairs']].rename(columns={'min_epochs_per_night':'min_n2_epochs_per_visit','before_pairs':'retained_pairs'}).to_csv(RESULTS/'n2_threshold_retention.csv',index=False)
        keep=q.index[q.pair_min_after>=200]
        if not len(keep) or (not args.smoke and len(keep)!=2217): raise ValueError('Check cohort or increase smoke sample')
        jobs=[(root,stage,s,v,int(q.loc[s,f'shhs{v}_before']),int(q.loc[s,f'shhs{v}_after']),bool(args.smoke)) for s in keep for v in (1,2)]
        with (RESULTS/'private_channels.csv').open('w',encoding='utf8',newline='') as stream:
            import csv
            writer=csv.writer(stream)
            writer.writerow(['nsrrid','visit','Hz','secondary','stage_count','signal_epochs'])
            for i,row in enumerate(pool.map(convert,jobs),1):
                writer.writerow(row)
                if i%100==0: print(i,'prepared',flush=True)
    print('Pairs screened',n,'eligible',len(keep),flush=True)
if __name__=='__main__': main()
