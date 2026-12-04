"""
Core Layer - Cross-cutting Technical Services

This layer provides technical services that are used across multiple
application layers (Pipeline, DSE) without creating circular dependencies.

Following Clean Architecture principles:
- Domain Layer (innermost): Pure business logic
- Core Layer: Technical services (TLM simulator, metrics)
- Application Layers: Pipeline, DSE (depend on Domain + Core)
- Infrastructure Layer: External interfaces

Modules:
    evaluation: TLM simulator interface and implementations
    utils: Core utilities (reserved for future use)
"""

__all__ = ["evaluation"]
