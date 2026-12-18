"""First-principles ideal class group engine for quadratic and cubic number fields."""

from classgroup_engine.core.factor_base import FactorBase, PrimeIdealData, build_factor_base
from classgroup_engine.core.field_invariants import FieldInvariants, compute_field_invariants
from classgroup_engine.core.ideals import IdealHNF, IdealArithmetic
from classgroup_engine.core.relations import RelationHarvestResult, harvest_relations
from classgroup_engine.core.snf_solver import (
    ClassGroupGenerator,
    ClassGroupResult,
    smith_normal_form_naive,
    solve_class_group,
)

__all__ = [
    "ClassGroupGenerator",
    "ClassGroupResult",
    "FactorBase",
    "FieldInvariants",
    "IdealArithmetic",
    "IdealHNF",
    "PrimeIdealData",
    "RelationHarvestResult",
    "build_factor_base",
    "compute_field_invariants",
    "harvest_relations",
    "smith_normal_form_naive",
    "solve_class_group",
]
