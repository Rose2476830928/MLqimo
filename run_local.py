"""Portable launcher. Run from either the repository or its parent directory."""
import argparse, json, os, shutil, subprocess, sys, hashlib, tempfile
from pathlib import Path
BASE=Path(__file__).resolve().parent
PIN='7458fe18f19ed7bfdc93de08a90c291a76f432a8'
REMOTE='https://github.com/Rose2476830928/MLqimo.git'

def run(*args,log=None,env=None):
    line=list(map(str,args))
    if log is None:
        subprocess.run(line,env=env,check=True)
        return
    with open(log,'a',encoding='utf8') as f:
        with subprocess.Popen(line,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                encoding='utf8',errors='replace',env=env) as proc:
            for s in proc.stdout:
                f.write(s)
                f.flush()
                print(s,end='',flush=True)
            if proc.wait():
                raise SystemExit(f"step failed, see {log}")

def git(folder,*args):
    return subprocess.check_output(['git','-C',str(folder),*args],text=True).strip()

def rebuild(raw,home):
    # No writes to the source corpus or Git worktrees.
    raw=raw.resolve()
    if not (raw/'data/raw/CCPotery').is_dir() or not (raw/'data/raw/couplet').is_dir():
        raise ValueError('--raw-root must contain data/raw/CCPotery and data/raw/couplet')
    work=Path(tempfile.mkdtemp(prefix='rebuild-',dir=home))
    for name in ('prepare_original.py','rebuild_data.py','freeze_dataset.py'):
        shutil.copyfile(BASE/'raw_data'/name,work/name)
    # The frozen ZIP includes the preprocessor digest. Recover its original line endings.
    source=work/'prepare_original.py'
    text=source.read_text(encoding='utf-8-sig').replace('\r\n','\n')
    expected='90679aa2bd2caf3d783a4e34c5397a70b4dfd91698dbcf9aede00a67573f3e0e'
    versions=[(bom+x.replace('\n',nl)).encode('utf8') for nl in ('\n','\r\n')
              for bom in ('','\ufeff') for x in (text,text.rstrip('\n'),text.rstrip('\n')+'\n')]
    for version in versions:
        if hashlib.sha256(version).hexdigest()==expected:
            source.write_bytes(version)
            break
    env=dict(os.environ,ML_SOURCE=str(raw),PYTHONPATH=str(BASE))
    for name in ('rebuild_data.py','freeze_dataset.py'):
        run(sys.executable,'-u',work/name,env=env,log=work/'build.log')
    data=work/'poetry_full.zip'
    check_data(data)
    print('Verified data:',data)
    return data

def check_data(data):
    with data.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!='bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c':
            raise ValueError('Different dataset. Check original files and line endings; never bypass the frozen digest.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['bootstrap','prepare','verify','fetch','probe','check','train','test','summary','report','all'])
    p.add_argument('--home',type=Path,default=BASE.parent)
    inputs=p.add_mutually_exclusive_group()
    inputs.add_argument('--data',type=Path)
    inputs.add_argument('--raw-root',type=Path)
    p.add_argument('--series',default='local01')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--with-t5',action='store_true')
    p.add_argument('--doc-python',default=sys.executable)
    a=p.parse_args()
    import re
    if not re.fullmatch('[a-z][a-z0-9_-]{0,32}',a.series):
        p.error('invalid series')
    home=a.home.resolve()
    home.mkdir(parents=True,exist_ok=True)
    repo=home/'accepted'
    data=(a.data or home.parent/'MLqimo_AutoDL'/'poetry_full.zip').resolve()
    out=home/'runs'/a.series
    out.mkdir(exist_ok=True,parents=True)
    weights=home/'models'/'mengzi'
    probe=home/'runs'/('t5probe01' if a.series=='local01' else 't5_'+a.series)
    os.environ['PYTHONUTF8']='1'
    if a.raw_root:
        data=rebuild(a.raw_root,home)
    if a.action not in ('bootstrap','fetch','summary'):
        check_data(data)
    if a.action=='prepare':
        print('Ready',data)
        return
    if a.action in ('bootstrap','check','train','test','all'):
        if not repo.exists():
            # Isolated release workspace. No remote ref is written.
            run('git','clone','--config','core.autocrlf=false','--single-branch','--branch','exp/06-local-workflow',REMOTE,repo)
            run('git','-C',repo,'switch','-c','stable',PIN)
        if git(repo,'rev-parse','HEAD')!=PIN or git(repo,'branch','--show-current')!='stable' or git(repo,'status','--porcelain'):
            raise ValueError('A clean accepted snapshot is required, choose a new --home')
        print('local release',PIN)
    if (out/'preflight'/'checks.json').exists() and a.action in ('check','train','test','all'):
        existing=json.loads((out/'preflight'/'checks.json').read_text(encoding='utf8'))['signature']
        if existing['device']!=a.device:
            raise ValueError('Switching devices requires a new --series')
    if a.action in ('fetch','probe') or (a.action=='all' and a.with_t5):
        if not (weights/'files.json').is_file() or a.action=='fetch':
            run(sys.executable,BASE/'model_fetch.py','--folder',weights,log=home/'fetch.log')
        if a.action!='fetch' and (probe/'summary.json').exists():
            if json.loads((probe/'summary.json').read_text(encoding='utf8'))['config']['device']!=a.device:
                raise ValueError('Choose a new --series for a different probe device')
            print('Found previous T5 probe',probe)
        if a.action!='fetch' and not (probe/'summary.json').exists():
            run(sys.executable,'-u',BASE/'t5_probe.py','--data',data,'--out',probe,'--folder',weights,
                '--device',a.device,log=home/'probe_run.log')
    if a.action in ('check','train','test','all'):
        steps=[a.action] if a.action!='all' else ['check','train','test']
        for step in steps:
            if step=='check' and (out/'preflight'/'checks.json').is_file() and a.action=='all':
                continue
            if step=='train' and (out/'lock.json').is_file():
                print('already locked')
                continue
            if step=='test' and (out/'summary.json').is_file():
                print('already evaluated')
                continue
            run(sys.executable,'-u',repo/'workflow.py',step,'--data',data,'--out',out,'--threads','6',
                '--device',a.device,log=out/(step+'.log'))
    if a.action in ('verify','all'):
        run(sys.executable,'-u',BASE/'verify_local.py','--data',data,'--out',out,log=out/'verify.log')
    if a.action in ('summary','report','all'):
        d=json.loads((out/'summary.json').read_text(encoding='utf8'))
        for task,item in d['tasks'].items():
            print(task,item['selected'],'test B0 / GRU',d['test'][task]['B0']['bleu'],d['test'][task]['block']['bleu'])
        if a.action!='summary':
            run(a.doc_python,BASE/'build_report.py','--home',home,'--series',a.series,'--data',data)
if __name__=='__main__':
    main()
