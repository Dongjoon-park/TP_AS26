"""
NetTLM-DSE: Neural Network Hardware Mapping Optimization Framework

A SystemC-based TLM simulation framework for optimal hardware mapping exploration.

This framework provides:
- Neural network graph modeling and analysis
- Hardware configuration and constraints
- Design Space Exploration (DSE) algorithms
- TLM-based cycle-accurate simulation
- Multi-objective optimization (time, energy, area, cost)

Architecture:
- domain: Core business logic (framework-independent)
- pipeline: 4-stage orchestration (Setup, Filter, Grouping, Simulation)
- dse: Design Space Exploration algorithms
- core: Cross-cutting technical services (TLM simulator)
- infrastructure: External interface adapters
- common: Shared utilities and configuration
"""

__version__ = "0.5.0"
__author__ = "JunsuSDL"
__email__ = "junsuheo@konkuk.ac.kr"
__license__ = "MIT"

# Core exports (optional, for convenience)
__all__ = [
    "__version__",
    "__author__",
    "__email__",
    "__license__",
]
