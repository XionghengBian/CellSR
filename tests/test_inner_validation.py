import numpy as np
import pandas as pd
from cellsr.tasks import TaskFactory
from cellsr.search import EquationCandidate
from cellsr.expression import ExpressionNode,ExpressionGenome
from cellsr.validation import validate_candidates,domain_probe

def candidate(expression):
    return EquationCandidate('task',ExpressionGenome(expression),0.,1,1.)

def test_inner_validation_selects_generalizing_candidate():
    fit=pd.DataFrame({'x':[0.,1.,2.],'y':[0.,1.,2.]})
    val=pd.DataFrame({'x':[3.,4.],'y':[3.,4.]})
    task=TaskFactory().static_relation('task',fit,['x'],'y')
    good=candidate(ExpressionNode.variable('x'))
    bad=candidate(ExpressionNode.constant(1.))
    accepted,records=validate_candidates([bad,good],task,val)
    assert accepted[0] is good
    assert len(records)==2

def test_domain_probe_detects_log_denominator_pole_without_test_labels():
    fit=pd.DataFrame({'x':[2.,3.,4.],'y':[1.,1.,1.]})
    task=TaskFactory().static_relation('task',fit,['x'],'y')
    bad=candidate(ExpressionNode.op('div',[ExpressionNode.constant(1.),ExpressionNode.op('log_abs',[ExpressionNode.variable('x')])]))
    accepted,records=validate_candidates([bad],task,fit,overrides={'x':(.1,10.)})
    assert not accepted
    assert records[0]['domain_amplification']>100

def test_probe_uses_only_declared_input_columns():
    frame=pd.DataFrame({'x':[0.,1.],'secret_outer_label':[100.,200.]})
    probe=domain_probe(frame,['x'])
    assert list(probe.columns)==['x']
