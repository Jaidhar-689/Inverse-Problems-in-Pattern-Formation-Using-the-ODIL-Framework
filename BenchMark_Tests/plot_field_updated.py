# Plot poisson field computed by ODIL and reference solution. The data is read from a pickle file dumped by poisson.py.

import argparse
import os
import pickle

import matplotlib.pyplot as plt

from odil import plotutil

plotutil.set_extlist(["png"])


def plot_field(path, u_odil, u_ref, vmax):
    extent = [0, 1, 0, 1]
    fig, axes = plt.subplots(1, 2, figsize=(3, 1.5))
    fig.subplots_adjust(hspace=0.03, wspace=0.03)
    for ax, u, title in zip(axes, [u_odil, u_ref], ["ODIL", "reference"]):
        ax.spines[:].set_visible(True)
        ax.spines[:].set_linewidth(0.25)
        ax.imshow(
            u.T,
            interpolation="bilinear",
            cmap="PuOr_r",
            # cmap="jet",
            vmin=-vmax,
            vmax=vmax,
            extent=extent,
            origin="lower",
            aspect="equal",
        )
        ax.set_title(title, y=0.97)
        ax.set_xticks([])
        ax.set_yticks([])
    # # Plot relative error
    # error = abs(u_odil - u_ref) / (abs(u_ref) + 1e-8)
    # ax = axes[2]
    # ax.spines[:].set_visible(True)
    # ax.spines[:].set_linewidth(0.25)
    # im = ax.imshow(
    #     error.T,
    #     interpolation="bilinear",
    #     cmap="magma_r",
    #     vmin=0,
    #     vmax=vmax,
    #     extent=extent,
    #     origin="lower",
    #     aspect="equal",
    # )
    # ax.set_title("relative error", y=0.97)
    # ax.set_xticks([])
    # ax.set_yticks([])
    # cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    # cbar = fig.colorbar(axes[0].images[0], cax=cbar_ax)
    # cbar.ax.tick_params(width=0.25)
    plotutil.savefig(fig, path)
    plt.close(fig)


def main(out_dir):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=out_dir + "/data.pickle")
    parser.add_argument("--out", type=str, default=out_dir + "/field")
    parser.add_argument("--vmax", type=float, default=1)
    args = parser.parse_args()

    with open(args.data, "rb") as f:
        data = pickle.load(f)
        u_odil = data["u"]
        u_ref = data["ref_u"]

    plot_field(args.out, u_odil, u_ref, vmax=args.vmax)


if __name__ == "__main__":
    for out_dir in os.listdir("runs_poisson"):
        out_dir = os.path.join("runs_poisson", out_dir)
        if os.path.isdir(out_dir):
            main(out_dir)
            # pass
    # out_dir = "runs_poisson/1out_poisson_hat"
    # main(out_dir)
    # out_dir = "runs_poisson/2out_poisson_hat"
    # main(out_dir)
    # out_dir = "runs_poisson/2out_poisson_hat_rel_error"
    # main(out_dir)