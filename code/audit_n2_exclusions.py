"""Audit all count-based exclusions from paired EDF files and stage annotations."""
from pathlib import Path
import os,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree
import pandas as pd
from n2_signal_qc import count_from_edf
R=Path(__file__).resolve().parents[1]/'results'
def verify(job):
    root,s,v,pre,post,stage=job
    if stage:
        wave='shhs'+str(v)
        xml=root/'annotations-events-profusion'/wave/f'{wave}-{s}-profusion.xml'
        doc=ElementTree.parse(xml)
        assert doc.findtext('EpochLength')=='30'
        assert sum(int(n.text)==2 for n in doc.findall('SleepStages/SleepStage'))==pre<200
    else:
        assert count_from_edf(root,str(s),str(v),pre)==post<200
    return int(stage)
if __name__=='__main__':
    root=Path(sys.argv[1])/'shhs'
    q=pd.read_csv(R/'n2_signal_qc_by_participant.csv').set_index('nsrrid',verify_integrity=True)
    a=pd.read_csv(root/'datasets/shhs1-dataset-0.21.0.csv',encoding='latin1',usecols=['nsrrid','gender','age_s1']).set_index('nsrrid').loc[q.index]
    a['stage']='included'
    jobs=[]
    good=q.pair_min_after>=200
    g=a.loc[good].age_s1//5
    a.loc[g.index[g.groupby(g).transform('size')<50],'stage']='gallery'
    for s,row in q.loc[~good].iterrows():
        stage=row.pair_min_before<200
        v=min((1,2),key=lambda v:row[f'shhs{v}_before' if stage else f'shhs{v}_after'])
        a.loc[s,'stage']='insufficient_N2' if stage else 'QC'
        jobs.append((root/'polysomnography',s,v,row[f'shhs{v}_before'],row[f'shhs{v}_after'],stage))
    with ProcessPoolExecutor(int(os.environ.get("N2_WORKERS",6))) as pool:
        results=list(pool.map(verify,jobs))
    print('XML exclusions',sum(results),'EDF + XML exclusions',len(results)-sum(results))
    out=pd.crosstab(a.gender,a.stage)
    out['retention_pct']=100*out.included/out.sum(axis=1)
    print(out)
    out.to_csv(R/'audit_n2_exclusions.csv')
