"""
Custom exception classes for DSE Framework with fail-fast behavior.

All exceptions include:
- Clear error message explaining what went wrong
- Context about where the error occurred
- Suggestions for how to fix the problem
"""


class DSEFrameworkError(Exception):
    """Base exception class for all DSE Framework errors"""

    pass


class ValidationError(DSEFrameworkError):
    """Raised when schedule validation fails"""

    pass


class SchedulerError(DSEFrameworkError):
    """Raised when scheduler encounters an error"""

    pass


class StageError(DSEFrameworkError):
    """Raised when a pipeline stage fails"""

    pass


class ConfigurationError(DSEFrameworkError):
    """Raised when configuration is invalid or missing"""

    pass


class FileOperationError(DSEFrameworkError):
    """Raised when file operations fail"""

    pass


class WorkspaceError(DSEFrameworkError):
    """Raised when workspace operations fail"""

    pass


class GraphError(DSEFrameworkError):
    """Raised when graph operations fail"""

    pass


class PartitioningError(DSEFrameworkError):
    """Raised when partitioning operations fail"""

    pass


class SimulationError(DSEFrameworkError):
    """Raised when simulation operations fail"""

    pass


class MappingError(DSEFrameworkError):
    """Raised when mapping operations fail"""

    pass
