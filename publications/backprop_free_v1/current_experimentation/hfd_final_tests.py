"""Small CPU correctness checks. These are not real-data performance evidence."""
import ast
import contextlib
import io
import json
import tempfile
from pathlib import Path
import torch
import hfd_final_core as c


def run_checks():
    from hfd_final_oracle_diagnostics import anchors
    torch.set_num_threads(2)
    old_dtype=c.TANGENT_DTYPE;c.TANGENT_DTYPE=torch.float32
    result=anchors('cpu',tiny=True)
    print('PASS CPU exact-actuator/full-rank trajectory and new JVP channel audits')
    torch.manual_seed(19)
    model=c.ResidualMLP(8,3)
    x=torch.randn(4,3,32,32);y=torch.tensor([0,1,2,3])
    cache=c.primal_cache(model,x,y)
    credit=c.SparseForwardCredit(model,dict(estimator='control_variate',rank=2),19)
    for p in credit.priors:p.copy_(torch.randn_like(p))
    jacobians=[torch.randn(4,8,10) for _ in range(3)]
    exact=[torch.einsum('bwc,bc->bw',j,cache['lossgrad']) for j in jacobians]
    average=[torch.zeros_like(g) for g in exact]
    for start in range(0,8,2):
        dirs=[torch.eye(8)[:,start:start+2] for _ in range(3)]
        measured=[torch.einsum('wr,bwc->brc',u,j) for u,j in zip(dirs,jacobians)]
        reconstructed=credit.decode(cache,dirs,measured,update_prior=False)
        for a,g in zip(average,reconstructed):a.add_(g/4)
    for a,b in zip(average,exact):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6)
    # The current JVP must not update its prior before its own residual is decoded.
    before=[p.clone() for p in credit.priors]
    expected_credit=credit.decode(cache,dirs,measured,update_prior=False)
    got=credit.decode(cache,dirs,measured,update_prior=True)
    for i,(a,b,u,jvp) in enumerate(zip(got,expected_credit,dirs,measured)):
        torch.testing.assert_close(a,b)
        target=(jvp/cache['head_ln'][1][:,:,None]).mean(0)
        torch.testing.assert_close(credit.priors[i],before[i]+u@(target-u.T@before[i]))
    print('PASS residual-unbiasedness identity and update-after-decode predictor timing')
    for kind in ['coordinate','orthogonal','independent','control_variate']:
        m=c.ResidualMLP(8,3)
        opt=c.HFDOptimizer(m,dict(estimator=kind,rank=2),19)
        opt.step(x,y,.001)
        assert all(p.grad is None and not p.requires_grad and bool(torch.isfinite(p).all()) for p in m.parameters())
    for action in [lambda:torch.tensor(1.,requires_grad=True).backward(),
                   lambda:torch.autograd.grad(None,None),lambda:torch.func.vjp(lambda x:x,torch.ones(1))]:
        try:
            with c.forward_only_guard():action()
        except RuntimeError as error:
            assert 'prohibited reverse-mode' in str(error)
        else:raise AssertionError('Runtime guard failed')
    print('PASS all forward estimators execute under the guard; reverse entrypoints are rejected')
    # With full coordinate rank the corrected second moment must reduce to Adam.
    a=c.ResidualMLP(8,3);b=c.ResidualMLP(8,3);b.load_state_dict(a.state_dict())
    first=c.CoordinateHFDAdam(a);second=c.SamplingCorrectedAdam(b,[8]*3)
    for _ in range(4):
        grads=[torch.randn_like(p) for p in a.parameters()]
        first.step(grads,.001);second.step(grads,.001)
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q)
    tree=ast.parse(Path(c.__file__).read_text())
    forbidden={'backward','grad','vjp','jacrev','retain_grad','register_hook'}
    assert not [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in forbidden]
    print('PASS full-rank moment correction and final-core static reverse-call scan')
    check_reporting(result)
    c.TANGENT_DTYPE=old_dtype
    return result


def check_reporting(anchor):
    """Temporary artificial fixtures only; never publish them as experiments."""
    import hfd_final_support as support
    import hfd_final_cifar10 as driver
    import hfd_final_report as reporting
    prior_spec=reporting.specification(driver.CONFIGS['jacobian_prior16'])
    cv_spec=reporting.specification(driver.CONFIGS['jacobian_cv16'])
    assert prior_spec['name']=='HFD-JP v1.0'
    assert prior_spec['residual_guarantee'] is None and not prior_spec['unbiased_with_exact_jvps']
    assert not prior_spec['residual_correction_enabled']
    assert cv_spec['residual_guarantee'] and cv_spec['unbiased_with_exact_jvps']
    assert cv_spec['residual_correction_enabled']
    old_out=support.OUT
    try:
        with tempfile.TemporaryDirectory(prefix='hfd-final-report-fixture-') as directory:
            support.OUT=Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                reporting.generate()
                assert json.loads((support.OUT/'hfd_final_results.json').read_text())['verdict'] is None
                arms=['adamw','orthogonal16','jacobian_prior16']
                support.save('calibration_completed.json',{'arms':arms,'sources':support.sources()})
                for i,name in enumerate(arms):
                    support.save('cal_'+name+'.json',{
                        'status':'complete','final_evaluation_accuracy':[.60,.54,.55][i],
                        'final_evaluation_loss':1.2,'final_train_loss':1.3,'final_train_accuracy':.5,
                        'clean_train':{'accuracy':.55},'training_seconds':100.,
                        'initial_parameters_sha256':'fixture','first_augmented_batch_sha256':'fixture'})
                driver.freeze()
                frozen=json.loads((support.OUT/'frozen_algorithm.json').read_text())
                assert frozen['name']=='jacobian_prior16' and not frozen['selected_using_official_test']
                support.save('anchor_diagnostics.json',anchor)
                for seed in driver.SEEDS:
                    for method in ['hfd','adamw']:
                        accuracy=.57 if method=='hfd' else .60
                        run={'status':'complete','seed':seed,'steps':19500,'epochs':50,
                            'identity':{'config':frozen['config'] if method=='hfd' else driver.CONFIGS['adamw']},
                            'initial_parameters_sha256':str(seed),'first_augmented_batch_sha256':str(seed),
                            'strict_forward_guard_active':method=='hfd','uses_reverse_mode_credit':method!='hfd',
                            'nan_or_divergence':False,'final_train_loss':1.2,'final_train_accuracy':.6,
                            'final_evaluation_loss':1.2,'final_evaluation_accuracy':accuracy,
                            'best_evaluation_accuracy':accuracy,'total_seconds':100.,'training_seconds':90.,
                            'examples_per_second':1000.,'training_examples_per_second':1100.,
                            'peak_allocated_mib':100.,'clean_train':{'accuracy':.6},
                            'curve':[{'epoch':i,'train_accuracy':.6,'evaluation_accuracy':accuracy} for i in range(1,51)]}
                        support.save(f'final_{method}_{seed}.json',run)
                reporting.generate()
                result=json.loads((support.OUT/'hfd_final_results.json').read_text())
                assert result['verdict']=='FINAL HFD FOUND'
                assert result['algorithm']['residual_guarantee'] is None
                assert result['algorithm']['name']=='HFD-JP v1.0'
                assert 'strong parity not yet reached' in result['verdict_qualification']
                assert result['comparison']['minimum_criterion_met'] and not result['comparison']['strong_criterion_met']
                assert result['missing_measurements']==['scaling_benchmark.json']
                (support.OUT/'final_hfd_1525.json').unlink()
                reporting.generate()
                assert json.loads((support.OUT/'hfd_final_results.json').read_text())['verdict'] is None
                support.save('final_hfd_1525_failure.json',{'fixture_only':True,'failure_type':'FloatingPointError'})
                reporting.generate()
                assert json.loads((support.OUT/'hfd_final_results.json').read_text())['verdict']=='NO COMPETITIVE SPARSE-FORWARD HFD FOUND'
    finally:support.OUT=old_out
    print('PASS calibration-only freeze and incomplete/complete/failed report fixtures; temporary data deleted')


if __name__=='__main__':run_checks()
