"""Selective refitting of independently selected symbolic candidates.

Sharing is explicitly declared by basis raw strings in task metadata; no
physical parameter is inferred from a display label or an inverse coefficient.
"""
from __future__ import annotations
import copy
import numpy as np
import sympy as sp
from .trusted_coupling import LinearLaw, trusted_joint_fit, CouplingDecision
from .validation import validate_candidates


def canonicalize_affine_basis(candidate, inputs):
    """Fold exact affine redundant features, never numerically delete columns.

    Only unprotected polynomial primitives are eligible. Constant/variable
    anchor columns retain their declared meanings. No fit/test data are used.
    """
    basis=candidate.metadata.get('fitted_basis',[])
    if candidate.coefficients is None or not basis:return candidate
    signatures=[node.raw_str() for node in basis]
    anchors={str(sp.Integer(1)):next((i for i,node in enumerate(basis) if node.kind=='const' and float(node.value)==1.),None)}
    anchors.update({name:signatures.index(name) for name in inputs if name in signatures})
    if anchors['1'] is None or any(name not in anchors for name in inputs):return candidate
    def polynomial_only(node):
        return node.kind in ['var','const'] or (node.value in ['add','sub','mul','neg','square','cube'] and all(polynomial_only(child) for child in node.children))
    symbols=[sp.Symbol(name) for name in inputs];folds={}
    for index,node in enumerate(basis):
        if index in anchors.values() or not polynomial_only(node):continue
        try:
            polynomial=sp.Poly(node.to_sympy(),*symbols)
            if polynomial.total_degree()>1:continue
            constant=polynomial.coeff_monomial(1)
            weights={anchors['1']:float(constant)}
            weights.update({anchors[name]:float(polynomial.coeff_monomial(symbol)) for name,symbol in zip(inputs,symbols)})
            if all(np.isfinite(list(weights.values()))):folds[index]=weights
        except (sp.PolynomialError,TypeError,ValueError):continue
    if not folds:return candidate
    revised=copy.deepcopy(candidate);coefficients=revised.coefficients.copy()
    for index,weights in folds.items():
        for anchor,weight in weights.items():coefficients[anchor]+=coefficients[index]*weight
    retained=[i for i in range(len(basis)) if i not in folds]
    revised.coefficients=coefficients[retained]
    revised.metadata['fitted_basis']=[basis[i].copy() for i in retained]
    revised.metadata.pop('fitted_expr',None);revised.metadata.pop('exact_expr_cached',None)
    revised.metadata['affine_columns_folded']=len(folds)
    revised.metadata['genome_coefficient']=0. if revised.genome.raw_str() not in [n.raw_str() for n in revised.metadata['fitted_basis']] else revised.metadata.get('genome_coefficient',0.)
    return revised


def couple_candidates(tasks, candidates, normalize_redundant_affine=False,
                      joint_information_mode=None, **gate_options):
    """Return new candidates and a decision; never mutate independent fallbacks.

    Each task must supply inner_validation_data and shared_coefficient_basis,
    a mapping parameter -> exact ExpressionNode.raw_str(). Structure selection
    precedes this call. Its conflict diagnostic is therefore not a calibrated
    post-selection test. Held-out test data must never be passed here.
    """
    original_candidates=candidates
    if normalize_redundant_affine:
        candidates={task.name:canonicalize_affine_basis(candidates[task.name],task.input_columns) for task in tasks}
    laws = []
    for task in tasks:
        candidate = candidates[task.name]
        basis = candidate.metadata.get('fitted_basis')
        validation = task.metadata.get('inner_validation_data')
        declaration = task.metadata.get('shared_coefficient_basis', {})
        if basis is None or validation is None or not declaration:
            return dict(candidates), CouplingDecision('mapping_unavailable', {}, {})
        signatures = [node.raw_str() for node in basis]
        columns = {}
        for parameter, signature in declaration.items():
            if signatures.count(signature) != 1:
                return dict(candidates), CouplingDecision('mapping_unavailable', {}, {'task': task.name})
            columns[parameter] = signatures.index(signature)
        fit = task.clean_data()
        def matrix(frame):
            data = {v: frame[v].to_numpy(float) for v in task.input_columns}
            return np.column_stack([node.evaluate(data) for node in basis])
        laws.append(LinearLaw(task.name, matrix(fit), fit[task.target_column].to_numpy(float),
                              matrix(validation), validation[task.target_column].to_numpy(float), columns))
    if joint_information_mode is None:
        decision = trusted_joint_fit(laws, **gate_options)
    else:
        # Opt-in development path; individual covariance gates do not apply when
        # individual parameters are unidentifiable. Keep the legacy default.
        from .joint_information import select_declared_links
        unsupported = set(gate_options) - {'max_links', 'max_law_degradation'}
        if unsupported:
            raise ValueError('Unsupported joint-information options: ' + ', '.join(sorted(unsupported)))
        selected = select_declared_links(laws, mode=joint_information_mode, **gate_options)
        diagnostics = dict(selected.diagnostics)
        diagnostics.update(joint_information_mode=joint_information_mode,
            joint_information=selected.estimate.diagnostics,
            selected_links=[{'parameter':link.parameter,'left':link.left,'right':link.right}
                            for link in selected.links],
            independent_fits=len(laws),joint_fits=selected.diagnostics['fit_count']-1)
        accepted = bool(selected.links) and selected.estimate.diagnostics['identifiable']
        status = 'shared_accepted' if accepted else (
            'joint_unidentifiable' if selected.links else selected.status)
        coefficients = selected.estimate.coefficients if accepted else {
            name: candidate.coefficients.copy() for name,candidate in original_candidates.items()}
        decision = CouplingDecision(status,coefficients,diagnostics)
    decision.diagnostics.setdefault('independent_fits', len(laws))
    decision.diagnostics.setdefault('joint_fits', 0)
    decision.diagnostics['candidate_validation_checks'] = 0
    if decision.status != 'shared_accepted':
        return dict(original_candidates), decision
    updated = {}
    for task, law in zip(tasks, laws):
        candidate = copy.deepcopy(candidates[task.name])
        candidate.coefficients = decision.coefficients[task.name].copy()
        candidate.metadata.pop('fitted_expr', None)
        candidate.metadata.pop('exact_expr_cached', None)
        candidate.metadata.pop('raw_fitness', None)
        candidate.mse = float(np.mean((law.fit_x @ candidate.coefficients - law.fit_y)**2))
        candidate.metadata['current_mse'] = candidate.mse
        # The evolved feature is last in the fitted basis when it is present.
        signatures = [node.raw_str() for node in candidate.metadata['fitted_basis']]
        if candidate.genome.raw_str() in signatures:
            candidate.metadata['genome_coefficient'] = float(candidate.coefficients[signatures.index(candidate.genome.raw_str())])
        accepted, _ = validate_candidates([candidate], task, task.metadata['inner_validation_data'],
            task.metadata.get('validation_domain'), task.metadata.get('domain_amplification_limit', 100.))
        decision.diagnostics['candidate_validation_checks'] += 1
        if not accepted:
            decision.status = 'domain_rejected'
            return dict(original_candidates), decision
        candidate.metadata['coupling_status'] = 'shared_accepted'
        candidate.metadata['coupling_diagnostics'] = copy.deepcopy(decision.diagnostics)
        updated[task.name] = candidate
    return updated, decision
