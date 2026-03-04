from dataclasses import dataclass, field
from typing import Callable, Tuple

from torch import nn


@dataclass
class PINNConfig:
    """Configuration for the 1D logistic PINN."""

    # network
    num_inputs: int = 1
    num_layers: int = 4
    num_neurons: int = 64
    activation: Callable[[], nn.Module] = field(default_factory=lambda: nn.Tanh())

    # logistic ODE du/dx = R * u * (1 - u)
    R: float = 1.0

    # boundary condition u(x0) = u0
    x_boundary: float = 0.0
    f_boundary: float = 0.5

    # training
    domain: Tuple[float, float] = (-5.0, 5.0)
    batch_size: int = 64
    num_iter: int = 10_000
    learning_rate: float = 1e-3

