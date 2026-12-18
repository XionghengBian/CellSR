"""Model selection on an inner validation set, never the outer test set."""
from __future__ import annotations
import numpy as np
import pandas as pd

def domain_probe(frame: pd.DataFrame, inputs: list[str], overrides=None) -> pd.DataFrame:
    """Axis probes in the observed box plus disclosed, fixed physical domains.

    Include 0/+1/-1 when in-domain to reveal protected-operator singularities.
    This is a finite numerical diagnostic, not a proof of global regularity.
    """
    overrides=overrides or {}; med=frame[inputs].median(); rows=[med.to_dict()]
    for name in inputs:
        lo,hi=overrides.get(name,(float(frame[name].min()),float(frame[name].max())))
        values=list(np.linspace(lo,hi,33))+[v for v in [-1.,0.,1.] if lo<=v<=hi]
        for value in values: row=med.to_dict();row[name]=value;rows.append(row)
    return pd.DataFrame(rows)[inputs]

def validate_candidates(candidates, task, validation, overrides=None, amplification_limit=100.):
    fit=task.clean_data();inputs=task.input_columns;y=validation[task.target_column].to_numpy(float)
    probe=domain_probe(pd.concat([fit,validation],ignore_index=True),inputs,overrides)
    scale=max(float(np.quantile(np.abs(fit[task.target_column]),.95)),float(fit[task.target_column].std()),1e-12)
    records=[];accepted=[]
    for candidate in candidates:
        try:
            prediction=candidate.predict({v:validation[v].to_numpy(float) for v in inputs})
            checked=candidate.predict({v:probe[v].to_numpy(float) for v in inputs})
            mse=float(np.mean((prediction-y)**2));amp=float(np.max(np.abs(checked))/scale)
            good=bool(np.isfinite(mse) and np.isfinite(checked).all() and amp<=amplification_limit)
            reason='ok' if good else 'nonfinite_or_domain_amplification'
        except Exception as error:
            mse=float('inf');amp=float('inf');good=False;reason=type(error).__name__
        record=dict(validation_mse=mse,domain_amplification=amp,domain_accepted=good,domain_status=reason)
        candidate.metadata.update(record);records.append(dict(expression=str(candidate.expr),**record))
        if good:
            # Comparable, dimensionless validation loss with a fixed complexity term.
            candidate.fitness=-mse/(scale*scale)-.001*candidate.complexity
            accepted.append(candidate)
    accepted.sort(key=lambda c:(-c.fitness,c.complexity))
    return accepted,records
