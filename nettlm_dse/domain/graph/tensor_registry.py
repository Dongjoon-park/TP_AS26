"""
Tensor registry for centralized tensor metadata management.
"""

from typing import TYPE_CHECKING, Dict, List, Optional

from pydantic import BaseModel, Field


if TYPE_CHECKING:
    import torch


class TensorInfo(BaseModel):
    """
    Tensor metadata - Single Source of Truth.

    Producer-based design: shape is defined by the node that creates the tensor.
    """

    tensor_name: str = Field(..., description="Unique tensor identifier")

    # Producer information
    producer_node: str = Field(..., description="Node ID that produces this tensor")
    shape: List[int] = Field(..., description="Original shape from producer")
    dtype: str = Field(..., description="Data type (e.g., 'float32', 'int64')")

    # Tensor role: weight (reused) vs activation (one-time)
    is_weight: bool = Field(
        default=False, description="True for weights/parameters, False for activations"
    )

    # Memory footprint (added in Stage 1)
    num_bytes: Optional[int] = Field(default=None, description="Tensor size in bytes")

    @classmethod
    def from_tensor(
        cls,
        tensor: "torch.Tensor",
        producer_node: str = "unknown",
        tensor_name: str = "unknown",
        is_weight: bool = False,
    ) -> "TensorInfo":
        """
        Create TensorInfo from a torch.Tensor.

        Args:
            tensor: PyTorch tensor to extract metadata from
            producer_node: Node ID that produces this tensor (default: "unknown")
            tensor_name: Unique tensor identifier (default: "unknown")
            is_weight: Whether this is a weight/parameter (default: False)

        Returns:
            TensorInfo instance with metadata extracted from tensor
        """

        # Extract shape as list of integers
        shape = list(tensor.shape)

        # Extract dtype as string
        #dtype = str(tensor.dtype).replace("torch.", "")
        dtype = "int8"  # Force dtype to int8

        # Calculate memory footprint
        element_size = tensor.element_size()
        num_elements = tensor.numel()
        num_bytes = element_size * num_elements

        return cls(
            tensor_name=tensor_name,
            producer_node=producer_node,
            shape=shape,
            dtype=dtype,
            is_weight=is_weight,
            num_bytes=num_bytes,
        )

    class Config:
        """Pydantic configuration."""

        validate_assignment = True
        extra = "forbid"


class TensorRegistry(BaseModel):
    """
    Central registry for all tensors in the graph.

    Provides single source of truth for tensor metadata,
    eliminating duplication across edges.
    """

    tensors: Dict[str, TensorInfo] = Field(
        default_factory=dict, description="Registry of all tensors (key: tensor_name)"
    )

    def register(self, tensor_info: TensorInfo) -> None:
        """
        Register a new tensor in the registry.

        Args:
            tensor_info: Tensor metadata to register

        Raises:
            ValueError: If tensor with same name already exists
        """
        if tensor_info.tensor_name in self.tensors:
            raise ValueError(f"Tensor '{tensor_info.tensor_name}' already registered in registry")
        self.tensors[tensor_info.tensor_name] = tensor_info

    def get(self, tensor_name: str) -> Optional[TensorInfo]:
        """
        Get tensor information by name.

        Args:
            tensor_name: Name of tensor to retrieve

        Returns:
            TensorInfo if found, None otherwise
        """
        return self.tensors.get(tensor_name)

    def exists(self, tensor_name: str) -> bool:
        """
        Check if tensor exists in registry.

        Args:
            tensor_name: Name of tensor to check

        Returns:
            True if tensor is registered, False otherwise
        """
        return tensor_name in self.tensors

    def update_shape(self, tensor_name: str, new_shape: List[int]) -> None:
        """
        Update tensor shape (use with caution).

        Args:
            tensor_name: Name of tensor to update
            new_shape: New shape to set

        Raises:
            KeyError: If tensor not found in registry
        """
        if tensor_name not in self.tensors:
            raise KeyError(f"Tensor '{tensor_name}' not found in registry")
        self.tensors[tensor_name].shape = new_shape

    class Config:
        """Pydantic configuration."""

        validate_assignment = True
        extra = "forbid"
