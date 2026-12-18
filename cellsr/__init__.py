"""CellSR: lightweight symbolic ecology for discovering physical laws."""

from .coupling import (
    GroupCandidate,
    LawCandidate,
    LawEvidenceLink,
    PhysicalLawSpec,
    PhysicalProcessSpec,
    ProcessCandidate,
    SharedParameterLink,
    SharedParameterSpec,
    TaskGroupSpec,
    summarize_law_candidate,
    summarize_process_candidate,
)
from .ecology import EcosystemConfig, EcosystemReport, SymbolicEcosystem
from .field_preparation import FieldPreparer, FieldSnapshot
from .field_task_discovery import FieldTaskProposer
from .population import SymbolicPlasticityConfig
from .tasks import DiscoveryTask

__all__ = [
    "DiscoveryTask",
    "EcosystemConfig",
    "EcosystemReport",
    "FieldPreparer",
    "FieldSnapshot",
    "FieldTaskProposer",
    "GroupCandidate",
    "LawCandidate",
    "LawEvidenceLink",
    "PhysicalLawSpec",
    "PhysicalProcessSpec",
    "ProcessCandidate",
    "SharedParameterLink",
    "SharedParameterSpec",
    "SymbolicEcosystem",
    "SymbolicPlasticityConfig",
    "TaskGroupSpec",
    "summarize_law_candidate",
    "summarize_process_candidate",
]
