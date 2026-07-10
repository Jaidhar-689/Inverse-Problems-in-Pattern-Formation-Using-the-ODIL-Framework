import argparse
import json
import os
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt

from fipy import (CellVariable, PeriodicGrid2D, GaussianNoiseVariable, TransientTerm, DiffusionTerm, Viewer, LinearGMRESSolver, LinearLUSolver) 
from fipy.tools import numerix 

numerix.random.seed(1)


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("--nx", type=int, default=128, help="Grid size in x")
    parser.add_argument("--ny", type=int, default=128, help="Grid size in y")
    parser.add_argument("--dx", type=float, default=1/4, help="Grid size in x")
    parser.add_argument("--dy", type=float, default=1/4, help="Grid size in y")

    parser.add_argument("--M", type=float, default=1.0, help="Mobility")
    parser.add_argument("--chi", type=float, default=2.3, help="Flory-Huggins deviation from ideal behavior")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Interface energy length scale")

    parser.add_argument("--duration", type=float, default=10000, help="Max simulated time (stops earlier if converged)")
    parser.add_argument("--rel_tol", type=float, default=1e-3, help="Early-stop threshold on L2 relative change")
    parser.add_argument("--dt_const", type=float, default=1, help="Used only if use_varying_dt is False")
    parser.add_argument("--use_varying_dt", type=bool, default=False, help="True: geometric dt ramp, False: constant dt")
    parser.add_argument("--inc_exp_dt", type=float, default=0.01, help="Increase exponential dt ramp by this amount")
    parser.add_argument("--dt_min", type=float, default=1e-2, help="Bounds for the varying-dt ramp")
    parser.add_argument("--dt_max", type=float, default=2.0, help="Bounds for the varying-dt ramp")
    
    parser.add_argument("--phi_clip", type=float, default=1e-8, help="Keep phi off the 0/1 singularities in f''(phi)")
    parser.add_argument("--clip_used", type=bool, default=False, help="Did we used the clip")
    parser.add_argument("--save_total", type=int, default=64, help="Total number of snapshots to save")
    parser.add_argument("--plot_every", type=int, default=50, help="Save a PNG snapshot every N accepted steps")
    
    parser.add_argument("--outdir", type=str, default="Cahn_Hilliard/Data/chi_dummy", help="Output directory")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")

    return parser.parse_args()


def Cahn_Hilliard(args):

    t_start = time.perf_counter()
    
    # ARGS ------------------------------
    nx, ny = args.nx, args.ny
    dx, dy = args.dx, args.dy

    M = args.M
    chi = args.chi
    epsilon = args.epsilon

    duration =args.duration
    rel_tol = args.rel_tol

    use_varying_dt = args.use_varying_dt
    dt_const = args.dt_const
    dt_min, dt_max = args.dt_min, args.dt_max

    # save_every = args.save_every
    save_total = args.save_total
    plot_every = args.plot_every
    phi_clip = args.phi_clip

    args.outdir = f"Cahn_Hilliard/Data/chi_{str(float(chi)).replace('.', '_')}_64"
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)


    mesh = PeriodicGrid2D(nx=nx, ny=ny, dx=dx, dy=dy)
    phi = CellVariable(name=r"$\phi$", mesh=mesh)

    phi.setValue(GaussianNoiseVariable(mesh=mesh, mean=0.5, variance=0.01))

    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 6))
    
    phi_2d = np.array(phi).reshape(nx, ny).T
    
    # Use imshow for 2D fields instead of plot()
    cax = ax.imshow(phi_2d, origin='lower', extent=[0, nx*dx, 0, ny*dy], cmap='jet', vmin=0.0, vmax=1.0)
    
    cbar = fig.colorbar(cax, ax=ax)
    cbar.set_label(r"Phase Fraction ($\phi$)", fontsize=12)
    
    ax.set_xlabel("Position (x)", fontsize=12)
    ax.set_ylabel("Position (y)", fontsize=12)
    ax.set_title("Time: 0.00", fontsize=12)
    fig.tight_layout()
    
    # Save initial snapshot
    fig.savefig(os.path.join(outdir, "snapshot_t=0.00.png"), dpi=150)

    PHI = phi.arithmeticFaceValue

    eq = (TransientTerm() ==
        DiffusionTerm(coeff=M * ((1 / PHI) + (1 / (1 - PHI)) - 2 * chi))
        - DiffusionTerm(coeff=(M, epsilon ** 2)))


    elapsed = 0.0
    i = 0
    dexp = np.log10(dt_min)

    rel_err_hist = []
    t_rel_err_hist = []
    initial_phi_arr = np.array(phi.copy()).reshape(nx, ny)
    phi_snapshots = [initial_phi_arr]
    t_snapshots = [elapsed]

    

    # LOOP ------------------------------
    while elapsed < duration:

        if use_varying_dt:
            dt = min(dt_max, 10 ** dexp)
            dexp += args.inc_exp_dt
        else:
            dt = dt_const

        phi_old_arr = np.array(phi.copy()).reshape(nx, ny)

        # eq.solve(phi, dt=dt, solver=LinearGMRESSolver())
        eq.solve(phi, dt=dt, solver=LinearLUSolver())
        mini,maxi = min(np.array(phi)), max(np.array(phi))
        if  mini < phi_clip or maxi > 1 - phi_clip:
            args.clip_used = True
            print(f"mini={mini:.2e}, maxi={maxi:.2e}, clipping to {phi_clip:.2e}, {1-phi_clip:.2e}")
            phi.setValue(np.clip(np.array(phi), phi_clip, 1 - phi_clip))

        phi_new_arr = np.array(phi.copy()).reshape(nx, ny)
        dphi = phi_new_arr - phi_old_arr
        rel_err = np.linalg.norm(dphi) / np.linalg.norm(phi_new_arr)
        # rel_err = np.linalg.norm(dphi/phi_new_arr)

        elapsed += dt
        i += 1
        rel_err_hist.append(rel_err)
        t_rel_err_hist.append(elapsed)

        # viewer.plot()
        print(f"{i}) elapsed={elapsed:.3f}, dt={dt:.4g}, L2 rel change={rel_err:.3e}")

        phi_snapshots.append(phi_new_arr.copy())
        t_snapshots.append(elapsed)

        # Update data matrix and title 
        cax.set_data(phi_new_arr.T)
        ax.set_title(f"Time: {elapsed:.2f}", fontsize=12)
        
        # Redraw the canvas
        fig.canvas.draw()
        fig.canvas.flush_events()
        
        if i % plot_every == 0:
            # Save the snapshot
            user_window_size = fig.get_size_inches()
            fig.set_size_inches(7, 6)
            fig.savefig(os.path.join(outdir, f"snapshot_t={elapsed:.2f}.png"), dpi=150)
            fig.set_size_inches(user_window_size)


        fully_ramped = (not use_varying_dt and elapsed >= duration/10) or (dt >= dt_max - 1e-9)
        # if fully_ramped and rel_err < rel_tol:
        if rel_err < rel_tol:
            print(f"Converged: L2 relative change {rel_err:.2e} < {rel_tol:.0e} "
                f"at t={elapsed:.2f}")
            break
        if rel_err == 0:
            print(f"Converged: L2 relative change {rel_err:.2e} == 0 "
                f"at t={elapsed:.2f}")
            break

    args.L2_rel_err = rel_err
    args.elapsed = elapsed
    print(f"Simulation finished at t={elapsed:.2f} after {i} steps")

    if not phi_snapshots or not np.array_equal(phi_snapshots[-1], phi_new_arr):
        phi_snapshots.append(phi_new_arr.copy())
        t_snapshots.append(elapsed)

    # viewer.plot(filename=os.path.join(outdir, f"final_t={elapsed:.2f}.png"))
    # Final plot update and save
    
    cax.set_data(phi_new_arr.T)
    ax.set_title(f"Time: {elapsed:.2f} (Final)", fontsize=12)
    fig.savefig(os.path.join(outdir, f"final_t={elapsed:.2f}.png"), dpi=150)
    
    plt.ioff() # Turn off interactive mode once the loop finishes
    plt.close(fig) # Close the live figure to prevent duplicate displays

    # SAVE to pkl ------------------------------
    total_snapshots = len(phi_snapshots)
    
    if total_snapshots < save_total:
        raise ValueError(f"Simulation ended too early ({total_snapshots} frames). Cannot extract {save_total} frames.")
        
    step = total_snapshots // save_total
    
    idx = np.arange(0, step * save_total, step)
    
    # Extract the exact uniform slices
    phi_array = np.stack(phi_snapshots, axis=-1)[..., idx]  
    t_array = np.array(t_snapshots)[idx]

    export_data = {"fields": {"u": [phi_array, t_array]}}

    pkl_path = os.path.join(outdir, f"data.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(export_data, f)
    print(f"Saved strictly uniform field history to {pkl_path}  (phi_array shape = {phi_array.shape})")


    # PLOT 
    plt.figure()
    plt.plot(t_rel_err_hist, rel_err_hist)
    plt.axhline(rel_tol, color="r", linestyle="--", label=f"tol = {rel_tol:.0e}")
    if use_varying_dt and ((np.log10(dt_max)-np.log10(dt_min))*100 < len(t_rel_err_hist) and dt_max > dt_min):
        plt.axvline(t_rel_err_hist[int((np.log10(dt_max)-np.log10(dt_min))*100)], color="b", linestyle="--", label=f"reached dt_max")
    plt.grid()
    plt.xlabel("Iteration")
    plt.ylabel(r"L2 relative change  $\|\phi_{new}-\phi_{old}\|_2 / \|\phi_{new}\|_2$")
    plt.yscale("log")
    plt.legend()
    plt.title("Convergence diagnostic")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "rel_err_log.png"), dpi=150)
    plt.close()

    t_end = time.perf_counter()
    args.runtime = t_end - t_start
    print(f"Total time: {t_end - t_start:.2f} s, or {(t_end - t_start)/60:.2f} min, or {(t_end - t_start)/3600:.2f} hrs")


def dump_args(args):

    with open(os.path.join(args.outdir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=4, sort_keys=True)
    print(f"Saved args to {os.path.join(args.outdir, 'args.json')}")


# def main():
#     args = parse_args()
#     Cahn_Hilliard(args)
#     dump_args(args)

def main():
    chi_values = [2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0]

    for chi_val in chi_values:
        args = parse_args()
        
        # 2. Hardcode your specified automation parameters
        args.chi = float(round(chi_val, 1)) # Guard against floating-point precision quirks
        args.dt_const = 1.0
        args.use_varying_dt = False        # Forces the script to use dt_const
        args.duration = 10000.0
        args.rel_tol = 1e-3

        if chi_val == 2.1:
            args.dt_const = 10
            args.rel_tol = 1e-4

        if chi_val == 2.2:
            args.rel_tol = 1e-4

        if chi_val == 3.0:
            args.dt_const = 0.1

        print("\n" + "="*60)
        print(f"STARTING SIMULATION FOR chi = {args.chi}")
        print(f"Parameters: dt={args.dt_const}, duration={args.duration}, rel_tol={args.rel_tol}")
        print("="*60 + "\n")
        
        # 3. Execute the simulation routines
        Cahn_Hilliard(args)
        dump_args(args)
        print(f"Simulation for chi = {args.chi} completed successfully!")


    print("\nAll 8 simulations completed successfully!")


if __name__ == "__main__":
    main()
    
