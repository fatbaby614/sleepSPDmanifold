"""One command, fresh private directory. Run from the project or the author archive."""
from pathlib import Path
import os,sys,shutil,subprocess,argparse,json,hashlib,platform,importlib.metadata as md

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shhs',required=True,type=Path,help='parent of shhs/')
    p.add_argument('--sleep-edf',required=True,type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--smoke',type=int,default=0,help='only prepare the first N pairs and compute their eligible matrices')
    a=p.parse_args()
    if a.workers<1 or a.smoke<0 or not __debug__: p.error('positive workers, nonnegative smoke count and assertions required')
    raw,sc,out=[t.resolve() for t in [a.shhs,a.sleep_edf,a.out]]
    code=Path(__file__).resolve().parent
    if out.exists() and (not out.is_dir() or any(out.iterdir())): p.error('choose a new or empty run directory')
    for f in [raw/'shhs/datasets'/f'shhs{v}-dataset-0.21.0.csv' for v in [1,2]]+[sc/'SC-subjects.xls',sc/'sleep-cassette',raw/'shhs/polysomnography']:
        if not f.exists(): p.error('missing '+str(f))
    out.mkdir(parents=True,exist_ok=True)
    (out/'code').mkdir()
    (out/'results').mkdir()
    hashes={}
    for f in [*code.glob('*.py'),code/'requirements.txt']:
        shutil.copy2(f,out/'code'/f.name)
        hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    env=dict(os.environ,N2_RAW_SHHS=str(raw/'shhs'),N2_WORKERS=str(a.workers),MPLBACKEND='Agg',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('PYTHONOPTIMIZE',None)
    packages={k:md.version(k) for k in ['numpy','pandas','scipy','matplotlib','pyedflib','xlrd']}
    (out/'run.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),versions=packages,sha256=hashes,parameters=vars(a)),default=str,indent=2))
    def run(script,*args):
        cmd=[sys.executable,'-u',str(out/'code'/(script+'.py')),*map(str,args)]
        print('Running',script,flush=True)
        with (out/(script+'.log')).open('w',encoding='utf8') as log:
            proc=subprocess.Popen(cmd,cwd=out,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8')
            for line in proc.stdout:
                print(line,end='',flush=True)
                log.write(line)
            if proc.wait(): raise subprocess.CalledProcessError(proc.returncode,cmd)
    w=['--workers',a.workers]
    stage=out/'prepared'
    run('n2_prepare_raw',raw,*w,'--smoke',a.smoke)
    if a.smoke:
        import pandas as pd
        t=pd.read_excel(sc/'SC-subjects.xls').set_index(['subject','night'],verify_integrity=True)
        if len(t)!=153: raise ValueError('Unexpected Sleep Cassette worksheet')
        print('Smoke check complete. No cohort estimates generated.')
        return
    run('n2_age_matched',stage,*w)
    for task in ['n2_identification','n2_fixed_gallery','n2_top1_bootstrap']: run(task)
    for task in ['n2_representation_comparison','n2_lead_duration']: run(task,stage,*w)
    run('n2_equipment_sensitivity',raw)
    run('n2_geometry_controls')
    run('n2_envelope_controls',stage,*w)
    run('n2_sleepedf_replication',sc,*w)
    run('n2_gallery_sensitivity',sc,*w)
    run('n2_revision_controls',stage,*w)
    run('n2_time_windows',stage,*w)
    run('audit_n2_windows')
    run('audit_n2_exclusions',raw)
    run('audit_n2_guards',stage)
    run('audit_n2_external',sc)
    run('sleepedf_windows',sc)
    run('sleepedf_window_loo',sc)
    run('n2_long_controls',stage,a.workers)
    run('n2_manuscript_figures')
    run('audit_n2_retrieval',raw)
    shutil.copyfile(out/'audit_n2_retrieval.log',out/'results/audit_n2_retrieval.txt')
    print('Complete. Private run directory:',out)
if __name__=='__main__': main()
