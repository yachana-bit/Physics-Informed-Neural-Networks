import torch
import matplotlib.pyplot as plt

from config import PINNConfig
from pinn import exact_logistic_solution, train_pinn


def evaluate(model: torch.nn.Module, config: PINNConfig):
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

    return x_eval, u_pred, u_exact


def plot_training_history(history: dict[str, list[float]]) -> None:
    iters = range(1, len(history["total"]) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(iters, history["total"], label="total loss")
    plt.plot(iters, history["interior"], label="interior loss", alpha=0.7)
    plt.plot(iters, history["boundary"], label="boundary loss", alpha=0.7)
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("PINN training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=150)


def plot_solution(
    x_eval: torch.Tensor,
    u_pred: torch.Tensor,
    u_exact: torch.Tensor,
) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(x_eval.numpy(), u_exact.numpy(), label="analytic solution", linewidth=2)
    plt.plot(x_eval.numpy(), u_pred.numpy(), "--", label="PINN prediction")
    plt.xlabel("x")
    plt.ylabel("u(x)")
    plt.title("Logistic ODE solution")
    plt.legend()
    plt.tight_layout()
    plt.savefig("solution_curve.png", dpi=150)


def main() -> None:
    config = PINNConfig()
    print("Training configuration:")
    print(config)

    model, history = train_pinn(config)
    x_eval, u_pred, u_exact = evaluate(model, config)

    plot_training_history(history)
    plot_solution(x_eval, u_pred, u_exact)

    # Also show figures interactively if running in a notebook/GUI session
    plt.show()


if __name__ == "__main__":
    main()

