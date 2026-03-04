from typing import Tuple

import torch
from torch import nn

from config import PINNConfig
from model import create_model


def pinn_u(x: torch.Tensor, model: nn.Module) -> torch.Tensor:
    """Forward pass of the PINN (solution approximation u(x))."""

    return model(x)


def pinn_residual(
    x: torch.Tensor,
    model: nn.Module,
    R: float,
) -> torch.Tensor:
    """ODE residual r(x) = du/dx - R * u * (1 - u).

    We differentiate u(x) w.r.t. x using autograd.
    """

    # make sure x is a leaf with gradients enabled
    x = x.detach().clone().requires_grad_(True)

    u = pinn_u(x, model)

    # du/dx
    ones = torch.ones_like(u)
    (du_dx,) = torch.autograd.grad(
        outputs=u,
        inputs=x,
        grad_outputs=ones,
        create_graph=True,
        retain_graph=True,
    )

    residual = du_dx - R * u * (1.0 - u)
    return residual


def pinn_loss(
    x: torch.Tensor,
    model: nn.Module,
    config: PINNConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Total PINN loss = interior + boundary.

    Returns total, interior, boundary losses for logging.
    """

    # interior (physics) loss on randomly sampled collocation points
    residual = pinn_residual(x, model, config.R)
    interior_loss = torch.mean(residual**2)

    # boundary condition loss u(x0) = u0
    x0 = torch.tensor([config.x_boundary], dtype=torch.float32)
    u0_true = torch.tensor([config.f_boundary], dtype=torch.float32)
    u0_pred = pinn_u(x0, model)
    boundary_loss = torch.mean((u0_pred - u0_true) ** 2)

    total_loss = interior_loss + boundary_loss
    return total_loss, interior_loss, boundary_loss


def sample_interior_points(config: PINNConfig) -> torch.Tensor:
    """Sample collocation points in the spatial domain."""

    x = torch.empty(config.batch_size, 1).uniform_(
        float(config.domain[0]), float(config.domain[1])
    )
    return x.squeeze(-1)


def exact_logistic_solution(x: torch.Tensor, R: float, u0: float) -> torch.Tensor:
    """Analytic solution of the logistic ODE for comparison/visualization.

    du/dx = R u (1 - u), u(0) = u0.
    u(x) = 1 / (1 + ((1 - u0) / u0) * exp(-R x))
    """

    c = (1.0 - u0) / u0
    return 1.0 / (1.0 + c * torch.exp(-R * x))


def train_pinn(
    config: PINNConfig,
) -> Tuple[nn.Module, dict[str, list[float]]]:
    """Train the PINN with a standard PyTorch optimizer.

    Returns the trained model and a history dict containing
    total, interior, and boundary losses.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    total_history: list[float] = []
    interior_history: list[float] = []
    boundary_history: list[float] = []

    for i in range(config.num_iter):
        model.train()

        # sample collocation points in the domain
        x = sample_interior_points(config).to(device)

        # compute total PINN loss
        loss, interior_loss, boundary_loss = pinn_loss(x, model, config)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_history.append(float(loss.item()))
        interior_history.append(float(interior_loss.item()))
        boundary_history.append(float(boundary_loss.item()))

        if (i + 1) % max(1, config.num_iter // 10) == 0 or i == 0:
            print(
                f"Iter {i + 1:5d}/{config.num_iter} | "
                f"total = {loss.item():.4e}, "
                f"interior = {interior_loss.item():.4e}, "
                f"boundary = {boundary_loss.item():.4e}"
            )

    history = {
        "total": total_history,
        "interior": interior_history,
        "boundary": boundary_history,
    }
    return model.to("cpu"), history

