"""Verify input routing, archived controls, and exact released-path equivalence."""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args();root=args.root.resolve();code=root/'base-code'
    sys.path[:0]=[str(code),str(code/'src')]
    import torch, dill, reproduce
    from split_inputs import SplitPolicy, SplitValue, SplitFilter
    from policy_gradients.torch_utils import ZFilter, Identity
    torch.set_num_threads(1)
    report={'routing':{},'archived_controls':{},'equivalence':{}}
    for a,c in [(False,True),(True,False),(True,True),(False,False)]:
        f=SplitFilter(ZFilter(Identity(),[3]) if a or c else Identity(),a,c)
        reference=ZFilter(Identity(),[3]) if a or c else Identity()
        for j in range(4):
            x=np.array([j+1.,2*j+4.,-3*j-1.]);y=f(x);z=reference(x)
            np.testing.assert_array_equal(y[:3],z if a else x)
            np.testing.assert_array_equal(y[3:],z if c else x)
        if a or c:assert f.original.rs.n==4
    actor=SplitPolicy(12,3,'xavier');critic=SplitValue(12,'xavier')
    x=torch.randn(4,12,requires_grad=True)
    actor(x)[0].sum().backward();assert (x.grad[:,6:]!=0).sum()==0
    assert x.grad[:,:6].abs().sum()>0
    x.grad.zero_();critic(x).sum().backward();assert (x.grad[:,:6]!=0).sum()==0
    assert x.grad[:,6:].abs().sum()>0
    assert actor.affine_layers[0].weight.shape[1]==critic.affine_layers[0].weight.shape[1]==6
    report['routing']={'single_statistics_update':True,'actor_critic_inputs_isolated':True,
                       'network_dimensions_unchanged':True}
    preset=reproduce.load_preset('humanoid_trpo')
    ignored={'out_dir','seed','env_backend','trpo_kl_schedule','norm_states'}
    for label,path,norm in [
        ('both_on',Path('/home/renku/work/trpo-norm-diagnostics/true-models/humanoid_trpo'),True),
        ('both_off',Path('/home/renku/work/trpo-false-revised-study/results/formal/humanoid_trpo'),False)]:
        for seed in range(40):
            folder=path/('seed-'+str(seed));p=json.loads((folder/'config.json').read_text())
            assert p['norm_states'] is norm and p['seed']==seed
            diff={k:(preset.get(k),p.get(k)) for k in set(preset)|set(p) if k not in ignored and preset.get(k)!=p.get(k)}
            assert not diff,diff
            s=json.loads((folder/'summary.json').read_text())
            assert s['status']=='completed' and s['completed_updates']==488
        report['archived_controls'][label]={'matched_seeds':40,'path':str(path),'configuration_match':True}
    runner=Path(__file__).parent/'run_one.py'
    def run(group,label,released=False):
        out=root/'preflight'/label
        cmd=[sys.executable,str(runner),'--code-root',str(code),'--output',str(out),
             '--group',group,'--seed','10000','--updates','3']
        if released:cmd.append('--released-control')
        subprocess.run(cmd,check=True)
        return out/'humanoid_trpo/seed-10000'
    for group in ('both_on','both_off'):
        baseline=run(group,group+'-released',True)
        routed=run(group,group+'-routed')
        a=torch.load(str(baseline/'model.pt'),map_location='cpu')
        b=torch.load(str(routed/'model.pt'),map_location='cpu')
        for key in ('policy_model','val_model'):
            assert a[key].keys()==b[key].keys()
            assert all(torch.equal(a[key][k],b[key][k]) for k in a[key]),group+' '+key
        assert (baseline/'metrics.csv').read_bytes()==(routed/'metrics.csv').read_bytes()
        assert (baseline/'effective_kl.csv').read_bytes()==(routed/'effective_kl.csv').read_bytes()
        with (baseline/'normalizers.pkl').open('rb') as f:a=dill.load(f)[0]['state_filter']
        with (routed/'normalizers.pkl').open('rb') as f:b=dill.load(f)[0]['state_filter'].original
        assert type(a)==type(b)
        if group=='both_on':
            assert a.rs.n==b.rs.n
            np.testing.assert_array_equal(a.rs.mean,b.rs.mean);np.testing.assert_array_equal(a.rs.var,b.rs.var)
        report['equivalence'][group]={'updates':3,'actor_and_critic_weights_exact':True,
            'training_metrics_exact':True,'effective_kl_exact':True,'normalizers_exact':True}
    for group in ('actor_off_critic_on','actor_on_critic_off'):
        p=run(group,group+'-smoke')
        s=json.loads((p/'summary.json').read_text());assert s['completed_updates']==3
        report[group]={'smoke_updates':3,'finite_training_passed':True}
    (root/'preflight-report.json').write_text(json.dumps(report,indent=2))
    print('PREFLIGHT PASSED: routing, 80 archived control configs, exact both-on/off parity, two mixed smokes',flush=True)

if __name__=='__main__':main()
