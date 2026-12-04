"""Sequential 80-run queue with auditable provenance and run-level resume."""
import argparse, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
from run_one import GROUPS, VARIANT, sha

def write(p, obj):
    temp = Path(str(p) + '.tmp')
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(p)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args();root=args.root.resolve();code=root/'base-code';out=root/'results/formal'
    groups=['actor_off_critic_on','actor_on_critic_off']
    scripts={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    protocol={'variant':VARIANT,'groups':groups,'seeds':list(range(40)),
              'game':'Humanoid-v2','updates':488,'transitions_per_update':2048,
              'workers':1,'scripts':scripts,'source_manifest_sha256':sha(code/'source_manifest.json'),
              'metric':'Mean of final five training-rollout returns',
              'resume':'Completed runs only; partial runs require explicit inspection, never overwritten.'}
    if (root/'protocol.json').exists():assert json.loads((root/'protocol.json').read_text())==protocol
    write(root/'protocol.json',protocol)
    def completed(group,seed):
        p=out/group/'humanoid_trpo'/('seed-'+str(seed))
        if not p.exists():return False
        s=json.loads((p/'summary.json').read_text()) if (p/'summary.json').exists() else {}
        if not (s.get('status')=='completed' and s.get('completed_updates')==488 and
                s.get('experiment_variant')==VARIANT and s.get('ablation_group')==group):
            raise RuntimeError('Partial or incompatible run, inspect before resume: '+str(p))
        m=json.loads((p/'manifest.json').read_text())
        assert m['adapter_sha256']=={n:scripts[n] for n in ('split_inputs.py','run_one.py')}
        assert tuple(s[k] for k in ('actor_norm_states','critic_norm_states'))==GROUPS[group]
        assert s['seed']==seed and s['training_env_steps']==999424
        return True
    done=sum(completed(g,s) for s in range(40) for g in groups)
    start=time.time()
    for seed in range(40):
        for group in groups:
            if completed(group,seed):continue
            status={'completed':done,'planned':80,'active_group':group,'active_seed':seed,
                    'active_update':0,'updates_per_run':488,'queue_started_unix':start}
            write(root/'progress.json',status)
            logpath=root/('active-'+group+'-seed-'+str(seed)+'.log')
            command=[sys.executable,'-u',str(Path(__file__).parent/'run_one.py'),
                     '--code-root',str(code),'--output',str(out/group),
                     '--group',group,'--seed',str(seed)]
            print('START',group,seed,flush=True)
            with logpath.open('w',buffering=1) as log:
                proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      universal_newlines=True,bufsize=1)
                status['pid']=proc.pid;write(root/'progress.json',status)
                for line in proc.stdout:
                    log.write(line)
                    match=re.search(r': (\d+)/488, reward=',line)
                    if match:
                        status['active_update']=int(match.group(1));status['updated_unix']=time.time()
                        write(root/'progress.json',status);print(line.strip(),flush=True)
                rc=proc.wait()
            if rc:
                status.update(status='failed',exit_code=rc,log=str(logpath));write(root/'progress.json',status)
                raise RuntimeError('Run failed; stopped without replacing its data: '+str(logpath))
            assert completed(group,seed);done+=1
            write(root/'progress.json',{'completed':done,'planned':80,'active_group':None,'active_seed':None})
    summary={}
    for group in groups:
        values=[json.loads((out/group/'humanoid_trpo'/('seed-'+str(s))/'summary.json').read_text())['final_5_training_rewards_mean'] for s in range(40)]
        a=np.array(values);rng=np.random.RandomState(20261124)
        b=a[rng.randint(40,size=(10000,40))].mean(axis=1)
        summary[group]={'n':40,'mean':float(a.mean()),'ci95':np.percentile(b,[2.5,97.5]).tolist(),'per_seed':values}
    write(root/'aggregate.json',summary)
    write(root/'progress.json',{'completed':80,'planned':80,'status':'completed','active_group':None,'active_seed':None})
    print('ALL 80 RUNS COMPLETE',flush=True)

if __name__=='__main__':main()
