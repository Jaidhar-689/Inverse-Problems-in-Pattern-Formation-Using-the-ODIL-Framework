
import argparse
import json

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
    parser.add_argument("--out_chi", type=str, default=f"{out_dir}/train_chi")
    parser.add_argument("--out_rel_chi", type=str, default=f"{out_dir}/train_rel_chi")
    parser.add_argument("--final_phi_rel_err_xyt", type=str, default=f"{out_dir}/final_phi_rel_err_xyt")
    parser.add_argument("--vmax", type=float, default=1)
    parser.add_argument("--chi_true", type=float, default=3.0)
    args = parser.parse_args()
    odil = np.genfromtxt(args.data, delimiter=",", names=True)


    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(out_dir, "args.json")

    # Resolve relative paths gracefully
    if not os.path.exists(json_path):
        p1 = os.path.abspath(os.path.join(script_dir, '..', out_dir, "args.json"))
        p2 = os.path.abspath(os.path.join(script_dir, out_dir, "args.json"))
        if os.path.exists(p1): json_path = p1
        elif os.path.exists(p2): json_path = p2
        
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            fipy_args = json.load(f)
        if "chi_true" in fipy_args:
            args.chi_true = fipy_args["chi_true"]
    else:
        print(f"--> Warning: args.json not found at {json_path}. Falling back to default parsed arguments.")
    try:
        fig, ax = plt.subplots(figsize=(2.5, 2))
        ax.plot(odil["epoch"] + 1, odil["loss"], label="Loss", c="C1")
        try:
            ax.plot(odil["epoch"] + 1, odil["norm_eqn"], label="norm_eqn", c="C2")
        except Exception as e:
            pass
        try:
            ax.plot(odil["epoch"] + 1, odil["norm_eqn_phi"], label="norm_eqn_phi", c="C3")
        except Exception as e:
            pass
        try:
            ax.plot(odil["epoch"] + 1, odil["norm_eqn_mu"], label="norm_eqn_mu", c="C4")
        except Exception as e:
            pass
        try:
            ax.plot(odil["epoch"] + 1, odil["norm_imp"], label="norm_imp", c="C5")
        except Exception as e:
            pass
        try:
            ax.plot(odil["epoch"] + 1, odil["df_dphi_rel_err"], label="df_dphi_rel_err", c="C6")
        except Exception as e:
            pass
        ax.set_xlabel("epoch")
        # ax.set_xscale("log")
        # ax.set_xticks(10 ** np.arange(0, 4.1, 1))
        ax.set_ylabel(r"error")
        ax.set_yscale("log")
        # try:
        #     vmax = int(np.log10(max(odil["loss"].max(), odil["norm_eqn"].max(), odil["norm_imp"].max())))
        #     vmin =( -4 if odil["loss"].min() < 1e-3 else (-3 if odil["loss"].min() < 1e-2 else 0))
        #     # vmin = 0
        #     # ax.set_ylim(10**0, 10**vmax)
        #     # ax.set_yticks(10 ** np.arange(vmin, vmax + 0.1))
        # except Exception as e:
        #     # pass
        #     vmin = -5
        #     vmax = 0

        # ax.set_ylim(10**vmin, 10**vmax)
        # ax.set_yticks(10 ** np.arange(vmin, vmax + 0.1))
        ax.legend(fontsize=6, loc="upper right", framealpha=0.5)
        plotutil.set_log_ticks(ax.yaxis)
        plotutil.apply_clip_box(ax, ax.lines, upper=(1.05, 1.05))
        plotutil.savefig(fig, args.out)
        plt.close(fig)
    except Exception as e:
        print(f"Error plotting loss history: {e}")
        print(f"Skipping loss plot. for {out_dir}")
    # Plot 2 chi vs epochs
    fig, ax = plt.subplots(figsize=(2.5, 2))
    ax.plot(odil["epoch"] + 1, odil["chi_pred"], label="chi_pred", c="C1")
    ax.axhline(args.chi_true, color="red", linestyle="--", label=rf"True $\chi$ ({args.chi_true})")
    ax.legend(fontsize=6, loc="upper right", framealpha=0.5)

    # x-axis
    ax.set_xlabel("epoch")
    # ax.set_xscale("log")
    # ax.set_xticks(10 ** np.arange(0, 4.1, 1))
    # y-axis
    ax.set_ylabel(r"Predicted $\chi$ ")
    
    ax.set_ylim(0,max(odil["chi_pred"].max(), args.chi_true) + 1)
    # plotutil.apply_clip_box(ax, ax.lines, upper=(1.05, 1.05))
    plotutil.savefig(fig, args.out_chi)
    plt.close(fig)
    
    try:
        # Plot 3 rel chi error vs epochs
        fig, ax = plt.subplots(figsize=(2.5, 2))
        rel_chi_err = np.abs((np.array(odil["chi_pred"]) - args.chi_true) / args.chi_true)

        ax.plot(odil["epoch"] + 1, rel_chi_err, label="rel_chi_err", c="C1")
        ax.axhline(0, color="red", linestyle="--", label=rf"True $\chi$ ({args.chi_true})")
        ax.legend(fontsize=6, loc="upper right", framealpha=0.5)
        ax.set_xlabel("epoch")
        ax.set_ylabel(r"Relative error $\chi$ ")
        ax.set_yscale("log")
        plotutil.savefig(fig, args.out_rel_chi)
        plt.close(fig)
    except:
        print("Error: No 'chi_pred' in ODIL history.")
    try:
        # Plot 4 final phi rel err vs epochs
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.semilogy(odil['epoch'], odil['rel_err_phi_xyt'], color="purple", lw=2)
        ax.set_title(r"Final $\phi$ relative error (mean over x,y,t) vs Epochs")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean relative error")
        ax.grid(True, ls=":", alpha=0.7)
        fig.tight_layout()
        plotutil.savefig(fig, args.final_phi_rel_err_xyt)
        plt.close(fig)
    except:
        print("Error: No 'rel_err_phi_xyt' in ODIL history.")
    
    

if __name__ == "__main__":

    for out_dir in os.listdir("Cahn_Hilliard/OUT_ODIL"):
        out_dir = os.path.join("Cahn_Hilliard/OUT_ODIL", out_dir)
        if os.path.isdir(out_dir):
            try:
                main(out_dir)
            except Exception as e:
                print(f"Error processing {out_dir}: {e}")