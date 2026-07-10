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
    parser.add_argument("--out", type=str, default=f"{out_dir}/train")
    parser.add_argument("--vmax", type=float, default=1)
    args = parser.parse_args()
    odil = np.genfromtxt(args.data, delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(1.5, 1.3))
    ax.plot(odil["epoch"] + 1, odil["error_u"], label="ODIL", c="C1")
    # x-axis
    ax.set_xlabel("epoch")
    ax.set_xscale("log")
    ax.set_xticks(10 ** np.arange(0, 4.1, 1))
    # y-axis
    if percent_scale:
        ax.set_ylabel(r"error %")
        vmax = int(np.log10(odil["error_u"].max()) + 1) 
        vmin = int(np.log10(odil["error_u"].min()) - 1)
    else:
        ax.set_ylabel(r"error")
        vmax = 1
        vmin = -3 if odil["error_u"].min() < 1e-2 else -2
    
    ax.set_yscale("log")
    ax.set_ylim(10**vmin, 10**vmax)
    ax.set_yticks(10 ** np.arange(vmin, vmax + 0.1))
    plotutil.set_log_ticks(ax.yaxis)
    plotutil.apply_clip_box(ax, ax.lines, upper=(1.05, 1.05))
    plotutil.savefig(fig, args.out)
    plt.close(fig)
    # print min and max error
    # print(f"ODIL: {out_dir}")
    # print(f"min error = {odil['error_u'].min():.2e}, max error = {odil['error_u'].max():.2e}")
    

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