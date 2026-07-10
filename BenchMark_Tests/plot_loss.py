# Plot training history of ODIL for the Poisson problem. The data is read from a CSV file dumped by poisson.py.
import argparse

import matplotlib.pyplot as plt
import numpy as np
import os

from odil import plotutil

plotutil.set_extlist(["png"])

def main(out_dir, percent_scale=False):
    parser = argparse.ArgumentParser()
    # print("outdir =", out_dir)
    parser.add_argument("--data", type=str, default=f"{out_dir}/train.csv")
    parser.add_argument("--out", type=str, default=f"{out_dir}/loss")
    parser.add_argument("--vmax", type=float, default=1)
    args = parser.parse_args()
    odil = np.genfromtxt(args.data, delimiter=",", names=True)

    fig, ax = plt.subplots(figsize=(3, 2.5))
    ax.plot(odil["epoch"] + 1, odil["loss"], label="ODIL", c="C1")
    # Plot norm_0 to norm_5 in same plot, with different colors and labels
    for i in range(6): # remove odil[f"norm_{i}"] = 0  
        epochs = (odil["epoch"] + 1)[odil[f"norm_{i}"] > 0]
        norm_i = odil[f"norm_{i}"][odil[f"norm_{i}"] > 0]
        ax.plot(epochs, norm_i, label=f"norm_{i}", c=f"C{i}")
    ax.legend(fontsize=6, loc="upper right", framealpha=0.5)
    
    # x-axis
    ax.set_xlabel("epoch")
    if epochs[-1] > 1000:
        pass
        # ax.set_xscale("log")
        # ax.set_xticks(10 ** np.arange(0, 4.1, 1))
    # y-axis
    if percent_scale:
        ax.set_ylabel(r"loss (%)")
    else:
        ax.set_ylabel(r"loss")
    max_loss = max(odil["loss"].max(),odil["norm_0"].max(), odil["norm_1"].max(), odil["norm_2"].max(), odil["norm_3"].max(), odil["norm_4"].max(), odil["norm_5"].max())
    min_loss = min(odil["loss"].min(),odil["norm_0"].min(), odil["norm_1"].min(), odil["norm_2"].min(), odil["norm_3"].min(), odil["norm_4"].min(), odil["norm_5"].min())
    if min_loss <= 1e-3:
        min_loss = 1e-3
    vmax = int(np.log10(max_loss) + 2) 
    vmin = int(np.log10(min_loss) - 1)
    ax.set_yscale("log")
    ax.set_ylim(10**vmin, 10**vmax)
    ax.set_yticks(10 ** np.arange(vmin, vmax + 0.1))
    plotutil.set_log_ticks(ax.yaxis)
    plotutil.apply_clip_box(ax, ax.lines, upper=(1.05, 1.05))
    plotutil.savefig(fig, args.out)
    plt.close(fig)
    # print min and max loss
    # print(f"ODIL: {out_dir}")
    # print(f"min loss = {odil['loss'].min():.2e}, max loss = {odil['loss'].max():.2e}")
    

if __name__ == "__main__":

    # plot train for all folders in 'run' folder
    # for out_dir in os.listdir("runs_poisson"):
    #     out_dir = os.path.join("runs_poisson", out_dir)
    #     if os.path.isdir(out_dir):
    #         # main(out_dir)
    #         pass
    for out_dir in os.listdir("odil-main-runs/runs_wave"):
        # if out_dir.startswith("out_wave"):
        out_dir = os.path.join("odil-main-runs/runs_wave", out_dir)
        if os.path.isdir(out_dir):
            main(out_dir)

    # out_dir = "runs_poisson/1out_poisson_hat"
    # out_dir = "runs_wave/1out_wave_tanh"
    # main(out_dir, percent_scale=True)
    main("out_veltracer")