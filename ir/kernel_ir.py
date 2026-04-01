"""Kernel IR definitions for KernelForge."""

from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class KernelOp:
    """Represents a single kernel operation in the intermediate representation."""
    name: str
    op_type: str
    inputs: List[str]
    outputs: List[str]
    shape: tuple
    attributes: Dict[str, Any] = field(default_factory=dict)

@dataclass
class KernelIR:
    """Container for a sequence of kernel operations and declared tensors."""
    ops: List[KernelOp]
    inputs: List[str]
    outputs: List[str]

    def add_op(self, op: KernelOp):
        """Append a KernelOp to the KernelIR op sequence."""
        self.ops.append(op)

