from typing import Callable

import torch
from torch import nn

from config import PINNConfig


class LinearNN(nn.Module):
    """Simple fully-connected network used as the PINN backbone."""

    def __init__(
        self,
        num_inputs: int,
        num_layers: int,
        num_neurons: int,
        activation: Callable[[], nn.Module],
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []

        # input layer
        layers.append(nn.Linear(num_inputs, num_neurons))
        layers.append(activation())

        # hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(num_neurons, num_neurons))
            layers.append(activation())

        # output layer (scalar field u(x))
        layers.append(nn.Linear(num_neurons, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ensure (N, num_inputs) shape and return (N,) field values
        x = x.reshape(-1, 1)
        return self.network(x).squeeze(-1)


def create_model(config: PINNConfig) -> nn.Module:
    """Factory to build the PINN model from a config."""

    activation_factory: Callable[[], nn.Module]
    if isinstance(config.activation, nn.Module):
        # if a module instance is passed, recreate its class
        activation_factory = config.activation.__class__
    else:
        activation_factory = config.activation

    model = LinearNN(
        num_inputs=config.num_inputs,
        num_layers=config.num_layers,
        num_neurons=config.num_neurons,
        activation=activation_factory,
    )
    return model

