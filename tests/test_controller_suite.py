import json
from omegaconf import OmegaConf
import pytest
from fourier.controller_suite import variants,configuration,comparison_index

def test_controller_matrix_separates_replanning_from_feedback():
    rows=variants('fourier')
    assert len(rows)==7
    assert {(r['replan'],r['feedback']) for r in rows if r['planner']=='gauss_newton'}=={(25,False),(25,True),(5,False),(5,True)}
    assert len(variants('lewm'))==4 and len(variants('dinowm'))==1
    assert {r['name'] for r in variants('lewm')}=={'cem_mpc5','gn_plan25','gn_mpc5','ilqr_plan25'}
    assert all(not r['feedback'] for r in variants('lewm'))
    assert {(r['replan'],r['feedback']) for r in rows if r['planner']=='ilqr'}=={(25,False),(25,True)}


def test_lewm_objectives_and_backend_preserve_cem_goal_only():
    base=OmegaConf.create(dict(model_family='lewm',environment=dict(family='pusht'),machine={},
        dataset={},protocol={},output={}))
    for case in variants('lewm'):
        cfg=configuration(base,case,checkpoint='weights',tasks='tasks',output='results',name=case['name'],count=50)
        assert cfg.protocol.budget==25 and not cfg.protocol.feedback
        if case['planner']=='cem':
            assert cfg.planner==dict(name='cem',num_samples=300,n_steps=30,topk=30,var_scale=1.)
        else:
            assert cfg.planner.backend=='torch' and cfg.planner.objective_smoothness==.1
            assert cfg.planner.objective_magnitude==0 and cfg.planner.starts==8 and cfg.planner.iterations==10
            assert 'sensitivity_backend' not in cfg.planner
            if case['planner']=='ilqr':assert cfg.planner.allow_autodiff
        assert cfg.protocol.replan_steps==(25 if case['once'] else 5)

def test_result_groups_preserve_protocol_and_reject_wrong_checkpoints(tmp_path):
    f=tmp_path/'results.json';f.write_text(json.dumps(dict(protocol='reference',checkpoint_sha256='a',task_list_sha256='t')))
    g=dict(name='cube_fourier_s42',environment='cube',variant='fourier',seed=42,
           reproduction_references=['existing/cem/results.json'],results=[dict(controller='cem',path=str(f),checkpoint_sha256='a')])
    result=comparison_index([g])['groups'][g['name']]
    assert result['reproduction_references']==g['reproduction_references']
    assert result['results'][0]['protocol']=='reference'
    g['results'][0]['checkpoint_sha256']='b'
    with pytest.raises(ValueError):comparison_index([g])


def test_comparison_index_keeps_legacy_feedback_timing_warning(tmp_path):
    f=tmp_path/'results.json';f.write_text(json.dumps(dict(protocol='closed_loop',timing={'plan_seconds':[3.],'gain_seconds':[1.]})))
    group=dict(name='pusht_fourier_s42',environment='pusht',variant='fourier',seed=42,
               results=[dict(controller='gn_plan25_tvlqr',path=str(f))])
    row=comparison_index([group])['groups'][group['name']]['results'][0]
    assert row['timing_schema']=='legacy_unspecified' and row['timing_note']
    value=json.loads(f.read_text());value['timing_schema']='disjoint_solver_gain_v2';f.write_text(json.dumps(value))
    row=comparison_index([group])['groups'][group['name']]['results'][0]
    assert row['timing_schema']=='disjoint_solver_gain_v2' and row['timing_note'] is None
