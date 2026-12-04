"""
Core Evaluation Module - Simulator Interfaces

Cross-cutting technical services for simulation execution.
Used by both Pipeline and DSE layers without creating circular dependencies.

Exports:
    SimulatorInterface: Abstract protocol for simulator implementations
    TLMSimulator: Concrete C++ TLM simulator implementation
    AnalyticalModel: Pure Python analytical model (no C++ dependency)
"""

from .analytical_model import AnalyticalModel
from .simulator_interface import SimulatorInterface
from .tlm_simulator import TLMSimulator


__all__ = ["SimulatorInterface", "TLMSimulator", "AnalyticalModel"]
