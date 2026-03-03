import torch

from config import PINNConfig
from pinn import exact_logistic_solution, train_pinn


def evaluate(model: torch.nn.Module, config: PINNConfig) -> None:
    x_eval = torch.linspace(config.domain[0], config.domain[1], 200)

    with torch.no_grad():
        u_pred = model(x_eval)
        u_exact = exact_logistic_solution(
            x_eval,
            R=config.R,
            u0=config.f_boundary,
        )

    mse = torch.mean((u_pred - u_exact) ** 2).item()

    print(f"Test MSE vs. analytic solution: {mse:.4e}")
    print("Sample predictions (x, u_pred, u_exact):")
    for i in torch.linspace(0, x_eval.numel() - 1, steps=5, dtype=torch.long):
        x_val = x_eval[i].item()
        u_p = u_pred[i].item()
        u_e = u_exact[i].item()
        print(f"x = {x_val: .3f}, u_pred = {u_p: .4f}, u_exact = {u_e: .4f}")


def main() -> None:
    config = PINNConfig()
    print("Training configuration:")
    print(config)

    model = train_pinn(config)
    evaluate(model, config)


if __name__ == "__main__":
    main()

