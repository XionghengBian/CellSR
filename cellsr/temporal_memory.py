"""Bounded, explicitly separable coefficient and structural archives.

Retrieval only evaluates current fit/inner-validation observations. Archived
coefficients are evaluated without fitting; archived structures are refitted.
"""
from dataclasses import dataclass
import copy
import numpy as np
from .search import SearchSeed
from .validation import validate_candidates

@dataclass
class MemoryConfig:
    structure_retrieval: bool = True
    coefficient_retrieval: bool = False
    archive_size: int = 12
    retrieve_limit: int = 4
    trigger_ratio: float = 2.
    trigger_floor: float = .01
    cooldown_windows: int = 2
    replacement_fraction: float = .2
    refitted_candidate_retrieval: bool = False
    coefficient_gate_z: float | None = None
    coefficient_gate_block_size: int = 5

def coefficient_reuse_supported(old_prediction, refit_prediction, target, z=1.96, block_size=5):
    """Chronological block-SE heuristic, not a formal coverage guarantee."""
    d=(np.asarray(refit_prediction)-target)**2-(np.asarray(old_prediction)-target)**2
    count=len(d)//block_size
    if count<4 or not np.isfinite(d).all():return False
    blocks=d[:count*block_size].reshape(count,block_size).mean(axis=1)
    return bool(blocks.mean()>max(0.,z*blocks.std(ddof=1)/np.sqrt(count)))

class TemporalMemory:
    def __init__(self, config):
        if config.archive_size < 1 or config.retrieve_limit < 0 or not 0 <= config.replacement_fraction <= 1 or (config.refitted_candidate_retrieval and not config.structure_retrieval):
            raise ValueError('Invalid memory capacity')
        self.config=config
        if config.coefficient_gate_z is not None and (not config.structure_retrieval or config.coefficient_gate_z < 0 or config.coefficient_gate_block_size < 1):
            raise ValueError('Coefficient gate requires structural refitting and valid threshold/block size')
        self.structures={}
        self.coefficients={}
        self.baseline={}
        self.last_trigger={}

    def remember(self, task, candidate):
        key=task.population_key
        signature=tuple(n.raw_str() for n in candidate.metadata.get('fitted_basis',[]))
        if not signature or candidate.coefficients is None:return
        # Independent stores: structure has no inherited coefficient vector.
        structures=self.structures.setdefault(key,{})
        structures[signature]=(candidate.genome.copy(),copy.deepcopy(candidate.metadata['fitted_basis']))
        coefficients=self.coefficients.setdefault(key,{})
        coefficients[signature]=copy.deepcopy(candidate)
        while len(structures)>self.config.archive_size:structures.pop(next(iter(structures)))
        while len(coefficients)>self.config.archive_size:coefficients.pop(next(iter(coefficients)))
        self.baseline[key]=float(candidate.metadata.get('validation_mse',candidate.mse))

    def retrieve(self, task):
        key=task.population_key;fit=task.clean_data();validation=task.metadata.get('inner_validation_data')
        stats=dict(structure_refits=0,coefficient_evaluations=0,retrieval_validation_checks=0,
                   trigger=False,replacement_fraction=0.,archive_size=len(self.structures.get(key,{})),refitted_candidates=0,
                   coefficient_gate_attempts=0,coefficient_gate_accepts=0)
        if validation is None:return [],[],stats
        scored=[];coefficient_candidates=[];old_errors=[];pending_coefficients={}
        for signature,archived in self.coefficients.get(key,{}).items():
            # Change diagnostic is counted even when coefficient retrieval off.
            prediction=archived.predict({v:validation[v].to_numpy(float) for v in task.input_columns})
            loss=float(np.mean((prediction-validation[task.target_column].to_numpy(float))**2))
            stats['coefficient_evaluations']+=1;old_errors.append(loss)
            if self.config.coefficient_retrieval:
                candidate=copy.deepcopy(archived)
                candidate.metadata.update(window_id=task.window_id,origin='coefficient_memory')
                candidate.mse=float(np.mean((candidate.predict({v:fit[v].to_numpy(float) for v in task.input_columns})-fit[task.target_column].to_numpy(float))**2))
                accepted,_=validate_candidates([candidate],task,validation)
                stats['retrieval_validation_checks']+=1
                if self.config.coefficient_gate_z is None:
                    coefficient_candidates.extend(accepted)
                else:
                    pending_coefficients[signature]=(accepted,prediction)
        if self.config.structure_retrieval:
            for signature,(genome,basis) in self.structures.get(key,{}).items():
                x={v:fit[v].to_numpy(float) for v in task.input_columns}
                matrix=np.column_stack([node.evaluate(x) for node in basis]);y=fit[task.target_column].to_numpy(float)
                coefficients=np.linalg.lstsq(matrix,y,rcond=None)[0];stats['structure_refits']+=1
                vx={v:validation[v].to_numpy(float) for v in task.input_columns}
                prediction=np.column_stack([node.evaluate(vx) for node in basis])@coefficients
                if signature in pending_coefficients:
                    accepted,old_prediction=pending_coefficients[signature]
                    stats['coefficient_gate_attempts']+=1
                    if coefficient_reuse_supported(old_prediction,prediction,validation[task.target_column].to_numpy(float),self.config.coefficient_gate_z,self.config.coefficient_gate_block_size):
                        coefficient_candidates.extend(accepted)
                        stats['coefficient_gate_accepts']+=len(accepted)
                loss=float(np.mean((prediction-validation[task.target_column].to_numpy(float))**2))
                stats['retrieval_validation_checks']+=1
                if np.isfinite(loss):
                    scored.append((loss,signature,genome))
                    if self.config.refitted_candidate_retrieval:
                        candidate=copy.deepcopy(self.coefficients[key][signature])
                        candidate.coefficients=coefficients
                        candidate.metadata['fitted_basis']=copy.deepcopy(basis)
                        candidate.metadata.pop('fitted_expr',None);candidate.metadata.pop('exact_expr_cached',None)
                        candidate.metadata.pop('raw_fitness',None)
                        candidate.metadata.update(window_id=task.window_id,origin='refitted_structure_memory')
                        candidate.mse=float(np.mean((matrix@coefficients-y)**2))
                        candidate.metadata['current_mse']=candidate.mse
                        signatures=[node.raw_str() for node in basis]
                        signature_index=signatures.index(genome.raw_str()) if genome.raw_str() in signatures else None
                        candidate.metadata['genome_coefficient']=float(coefficients[signature_index]) if signature_index is not None else 0.
                        candidate.metadata['feature_activity']=float(np.std(genome.evaluate(x)))
                        accepted,_=validate_candidates([candidate],task,validation,
                            overrides=task.metadata.get('validation_domain'),
                            amplification_limit=task.metadata.get('domain_amplification_limit',100.))
                        stats['retrieval_validation_checks']+=1
                        stats['refitted_candidates']+=len(accepted)
                        coefficient_candidates.extend(accepted)
        scale=max(float(np.var(fit[task.target_column])),1e-12)
        baseline=self.baseline.get(key,float('inf'))
        degraded=bool(old_errors and min(old_errors)>max(self.config.trigger_ratio*baseline,self.config.trigger_floor*scale))
        cooled=task.window_id-self.last_trigger.get(key,-10**9)>=self.config.cooldown_windows
        if degraded and cooled:
            stats['trigger']=True;stats['replacement_fraction']=self.config.replacement_fraction
            self.last_trigger[key]=task.window_id
        scored.sort(key=lambda item:(item[0],item[1]))
        seeds=[SearchSeed(genome.copy(),{'origin':'structure_retrieval'}) for _,_,genome in scored[:self.config.retrieve_limit]]
        coefficient_candidates.sort(key=lambda c:-c.fitness)
        return seeds,coefficient_candidates[:self.config.retrieve_limit],stats
