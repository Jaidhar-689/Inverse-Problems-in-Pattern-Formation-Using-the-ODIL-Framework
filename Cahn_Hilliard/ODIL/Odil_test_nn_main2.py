# Script for finding non ideal free energy using NN and ODIL using Method 2 (in report)

import argparse
import json
import os
import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d, CubicSpline  
from scipy.optimize import minimize 

import odil  
from odil.runtime import tf  
from odil import plotutil, printlog  

plotutil.set_extlist(["png"])


def laplacian(f, dx, dy, mod):
    # Standard 2nd order central difference
    d2f_dx2 = (mod.roll(f, -1, axis=1) - 2 * f + mod.roll(f, 1, axis=1)) / (dx**2)
    d2f_dy2 = (mod.roll(f, -1, axis=2) - 2 * f + mod.roll(f, 1, axis=2)) / (dy**2)
    return d2f_dx2 + d2f_dy2


def operator_odil(ctx):
    extra = ctx.extra
    mod = ctx.mod
    args = extra.args
    
    # Explicitly fetch dimension step sizes
    dt, dx, dy = ctx.step("t", "x", "y")
    it, ix, iy = ctx.indices("t", "x", "y")
    
    phi = ctx.field("phi")
    mu = ctx.field("mu")  # NEW: Fetch mu from the optimization state
    
    phi_old = mod.roll(phi, 1, axis=0)
    phi_old2 = mod.roll(phi, 2, axis=0) # Look back a second step for BDF2

    # phi_safe = mod.clip(phi_old, 1e-8, 1.0 - 1e-8)
    phi_safe = mod.clip(phi, 1e-8, 1.0 - 1e-8)
    phi_flat = mod.reshape(phi_safe, [-1, 1])
    
    # --- 1. Predict Free Energy & Auto-Differentiate ---
    (f_nonideal_flat,) = ctx.neural_net("chi_net")(phi_flat)
    df_dphi_raw = tf.gradients(f_nonideal_flat, phi_flat)[0] 

    # --- 2. The Gauge Anchor ---
    # Evaluate at phi = 0.5 to find the offset, then subtract it
    phi_center = mod.cast(0.5, dtype=phi_flat.dtype) * mod.ones([1, 1], dtype=phi_flat.dtype)
    (f_center,) = ctx.neural_net("chi_net")(phi_center)
    df_center = tf.gradients(f_center, phi_center)[0]
    
    df_dphi_anchored = df_dphi_raw - df_center
    
    # Reshape the anchored derivative back to the spatial-temporal grid
    df_dphi_nonideal = mod.reshape(df_dphi_anchored, ctx.size())

    # Total Derivative: Ideal term (analytical) + Non-ideal term (neural net)
    df_dphi = mod.log(phi_safe) - mod.log(1.0 - phi_safe) + df_dphi_nonideal

    # --- 3. Compute Spatial Derivatives ---
    lap_phi = laplacian(phi, dx, dy, mod)
    lap_mu = laplacian(mu, dx, dy, mod)
    
    # --- 4. Define the 2 PDE Residuals ---
    # Residual 1: Chemical Potential Equation
    eq_mu = mu - (df_dphi - (args.epsilon**2) * lap_phi)
    
    # Residual 2: BDF2 / Euler Time Discretization
    eq_phi_euler = (phi - phi_old) / dt - args.D * lap_mu
    eq_phi_bdf2 = (3.0 * phi - 4.0 * phi_old + phi_old2) / (2.0 * dt) - args.D * lap_mu
    
    # Apply BDF2 everywhere, but fall back to Euler for t=1
    eq_phi = mod.where(it == 1, eq_phi_euler, eq_phi_bdf2)
    
    # Mask out the t=0 boundary condition
    eq_phi = mod.where(it == 0, ctx.cast(0), eq_phi)
    
    # NEW: Return both equations
    res = [("eqn_phi", eq_phi), ("eqn_mu", eq_mu)]

    if extra.imp_size:
        k = args.kimp * (np.prod(ctx.size()) / extra.imp_size) ** 0.5
        fimp = extra.imp_mask * (phi - extra.imp_phi) * k
        res += [("imp", fimp)]
        
    return res


def parse_args():
    parser = argparse.ArgumentParser()
    # Initial Baseline Parameters (will be overwritten by args.json if found)
    parser.add_argument("--Nt", type=int, default=64, help="Grid size in t")
    parser.add_argument("--nx", type=int, default=128, help="Grid size in x")
    parser.add_argument("--ny", type=int, default=128, help="Grid size in y")
    parser.add_argument("--dx", type=float, default=0.25, help="Grid spacing in x")
    parser.add_argument("--dy", type=float, default=0.25, help="Grid spacing in y")
    parser.add_argument("--duration", type=float, default=1500, help="Max simulated time from Fipy")
    
    parser.add_argument("--D", type=float, default=1.0, help="Diffusivity/Mobility")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Interface energy length scale")
    parser.add_argument("--chi_true", type=float, default=0.0, help="True chi parameter for evaluation")
    # Neural Network Architecture for the Free Energy Term
    parser.add_argument("--arch_chi", type=int, nargs="*", default=[10, 10], help="Network architecture for non-ideal free energy term")

    parser.add_argument("--n_imp_t", type=int, default=64, help="Number of random time slices to impose. If 0, uses nimp instead.")
    parser.add_argument("--nimp", type=int, default=int(128*128*10), help="Number of random points to impose")
    parser.add_argument("--add_noise", type=bool, default=False, help="Boolean flag to apply Gaussian noise")
    parser.add_argument("--noise", type=float, default=0.01, help="Magnitude of perturbation of reference solution")

    parser.add_argument("--kimp", type=float, default=100.0, help="Weight of the imposed data term")
    parser.add_argument("--data_path", type=str, default="Cahn_Hilliard/Data/chi_dummy", help="Path to Fipy .pkl and args.json")

    # ODIL specific additions
    odil.util.add_arguments(parser)
    odil.linsolver.add_arguments(parser)

    # parser.set_defaults(frames=3, plot_every=1, report_every=1, history_every=1)
    parser.set_defaults(frames=3, plot_every=50, report_every=5, history_every=10)
    # parser.set_defaults(frames=3, plot_every=100, report_every=50, history_every=10)
    # parser.set_defaults(frames=3, plot_every=250, report_every=50, history_every=20)
    # parser.set_defaults(optimizer="newton")
    # parser.set_defaults(optimizer="adam")
    parser.set_defaults(optimizer="lbfgsb")
    parser.set_defaults(linsolver="direct")
    parser.set_defaults(epochs=500)
    parser.set_defaults(multigrid=1)
    parser.set_defaults(double=1)
    parser.set_defaults(data_path="Cahn_Hilliard/Data/chi_2_3_64")
    parser.set_defaults(outdir="Cahn_Hilliard/OUT_ODIL/chi_2_3_NN_2")
    # parser.set_defaults(lr=0.01)
    
    args = parser.parse_args()

    # Convert the relative path to an absolute path BEFORE odil changes the directory
    args.data_path = str(Path(args.data_path).resolve())
    
    # --- Dynamic args.json Loading ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(args.data_path, "args.json")
    
    # Resolve relative paths gracefully
    if not os.path.exists(json_path):
        p1 = os.path.abspath(os.path.join(script_dir, '..', args.data_path, "args.json"))
        p2 = os.path.abspath(os.path.join(script_dir, args.data_path, "args.json"))
        if os.path.exists(p1): json_path = p1
        elif os.path.exists(p2): json_path = p2
        
    if os.path.exists(json_path):
        printlog(f"--> Loading ground truth arguments from {json_path}")
        with open(json_path, 'r') as f:
            fipy_args = json.load(f)
            
        # Overwrite defaults with values fetched directly from FiPy generation state
        args.nx = fipy_args.get("nx", args.nx)
        args.ny = fipy_args.get("ny", args.ny)
        args.dx = fipy_args.get("dx", args.dx)
        args.dy = fipy_args.get("dy", args.dy)
        # args.duration = fipy_args.get("duration", args.duration)
        args.duration = fipy_args.get("elapsed", args.duration)
        args.epsilon = fipy_args.get("epsilon", args.epsilon)
        
        # Mapping FiPy variable names to ODIL
        if "M" in fipy_args:
            args.D = fipy_args["M"]
        if "chi" in fipy_args:
            args.chi_true = fipy_args["chi"]
    else:
        printlog(f"--> Warning: args.json not found at {json_path}. Falling back to default parsed arguments.")
        
    # Set the mathematical bounds using the finalized grid values
    args.xmax = args.nx * args.dx
    args.ymax = args.ny * args.dy
    
    return args


def _phi_rel_err(phi_pred, phi_true, mask, eps=1e-10):
    Nt = phi_pred.shape[0]
    abs_err = np.abs(phi_pred - phi_true)
    rel_err = abs_err / (np.abs(phi_true) + eps)

    # global (x, y, t) mean using only scattered points
    valid_flat = mask > 0.5
    mean_xyt = float(rel_err[valid_flat].mean()) if valid_flat.any() else float("nan")

    # per-t mean
    mean_per_t = np.full(Nt, np.nan)
    
    # True if at least one scattered point exists anywhere in this time slice
    t_has_data = np.any(valid_flat, axis=(1, 2))
    
    for ti in np.where(t_has_data)[0]:
        slice_mask = valid_flat[ti]
        mean_per_t[ti] = rel_err[ti][slice_mask].mean() 

    return mean_xyt, mean_per_t, t_has_data

    
@tf.function()
def eval_nonideal_term(domain, net, phi_vals, chi_true):
    # ODIL updates the state automatically before callbacks, 
    # so we don't need to manually map 'arrays' to the field here.
    phi_tensor = domain.mod.reshape(phi_vals, [-1, 1])
    phi_center = domain.mod.cast(0.5, dtype=phi_tensor.dtype) * domain.mod.ones([1, 1], dtype=phi_tensor.dtype)
    
    # Use GradientTape for eager-safe differentiation during callbacks
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(phi_tensor)
        tape.watch(phi_center)
        (f_raw,) = odil.core.eval_neural_net(net, [phi_tensor], domain.mod)
        (f_center,) = odil.core.eval_neural_net(net, [phi_center], domain.mod)
        
    df_dphi_raw = tape.gradient(f_raw, phi_tensor)
    df_center = tape.gradient(f_center, phi_center)
    del tape  # Clean up the persistent tape
    
    # Anchor the derivative
    df_dphi_anchored = df_dphi_raw - df_center
    
    # Anchor the Free Energy
    f_true_center = domain.mod.cast(0.25, dtype=phi_tensor.dtype) * chi_true
    f_shifted = f_raw - phi_tensor * df_center
    f_shifted_center = f_center - phi_center * df_center
    
    f_anchored = f_shifted - f_shifted_center + f_true_center
    
    return f_anchored, df_dphi_anchored


def plot_func(problem, state, epoch, frame, cbinfo=None):
    domain = problem.domain
    extra = problem.extra
    args = extra.args

    # Shared data extraction
    phi_pred    = np.array(domain.field(state, "phi"))   
    phi_true    = np.array(extra.imp_phi)                
    mask        = np.array(extra.imp_mask)               
    Nt          = phi_pred.shape[0]
    t_ref       = np.linspace(0.0, args.duration, Nt)

    mean_xyt, mean_per_t, t_has_data = _phi_rel_err(phi_pred, phi_true, mask)

# --- Figure 1: Thermodynamics & Relative Error ---
    phi_test = np.linspace(0.01, 0.99, 100).astype(domain.dtype)
    phi_test_cast = domain.cast(phi_test)
    chi_true_cast = domain.cast(args.chi_true)
    
    net = state.fields["chi_net"]
    f_learned, df_learned = eval_nonideal_term(domain, net, phi_test_cast, chi_true_cast)
    
    f_learned = np.array(f_learned).flatten()
    df_learned = np.array(df_learned).flatten()
    
    # Calculate True Derivatives and Free Energies
    f_ideal = phi_test * np.log(phi_test) + (1.0 - phi_test) * np.log(1.0 - phi_test)
    df_ideal = np.log(phi_test) - np.log(1.0 - phi_test)
    
    f_nonideal_true = args.chi_true * phi_test * (1.0 - phi_test)
    df_nonideal_true = args.chi_true * (1.0 - 2.0 * phi_test)
    
    # Calculate Total Free Energy (The Double-Well)
    f_total_pred = f_ideal + f_learned
    f_total_true = f_ideal + f_nonideal_true
    
    rel_err_df = np.abs(df_learned - df_nonideal_true) / (np.abs(df_nonideal_true) + 1e-10)

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Subplot A: Derivative (Left Y-Axis) & Free Energy (Right Y-Axis)
    line1 = ax1.plot(phi_test, df_learned, label=r"Pred $\frac{\partial f_{nonideal}}{\partial \phi}$", color="blue", lw=2)
    line2 = ax1.plot(phi_test, df_nonideal_true, label=rf"True $\chi(1-2\phi)$", color="red", ls="--", lw=2)
    ax1.set_xlabel(r"$\phi$")
    ax1.set_ylabel("Derivative Value")
    ax1.grid(True, ls=":", alpha=0.7)
    
    # Twin axis for Free Energy
    ax1_twin = ax1.twinx()
    line3 = ax1_twin.plot(phi_test, f_total_pred, label=r"Pred Total $f$", color="purple", lw=2)
    line4 = ax1_twin.plot(phi_test, f_total_true, label=r"True Total $f$", color="orange", ls="--", lw=2)
    ax1_twin.set_ylabel("Total Free Energy")
    
    # Combine Legends for Subplot A
    lines = line1 + line2 + line3 + line4
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=2)

    # Subplot B: Relative Error
    ax2.semilogy(phi_test, rel_err_df, label="Relative Error", color="purple", lw=2)
    ax2.set_title("Relative Error in Prediction")
    ax2.set_xlabel(r"$\phi$")
    ax2.set_ylabel("Error (Log Scale)")
    ax2.grid(True, ls=":", alpha=0.7)
    
    fig1.tight_layout()
    plotutil.savefig(fig1, "non_ideal_term_{:05d}".format(frame), printf=printlog)
    plt.close(fig1)

    # --- Figure 2: Phi Field Snapshots ---
    data_t_idx = np.where(t_has_data)[0]
    if data_t_idx.size == 0:
        snap_idx = np.linspace(0, Nt - 1, 5, dtype=int)
    else:
        # Pick up to 5 evenly spaced snapshots from times with reference data
        n_snaps  = min(5, data_t_idx.size)
        snap_idx = data_t_idx[np.round( np.linspace(0, data_t_idx.size - 1, n_snaps)).astype(int)]

    n_cols = len(snap_idx)
    fig2, axes2 = plt.subplots(3, n_cols, figsize=(4 * n_cols, 11), squeeze=False)
    fig2.suptitle(rf"$\phi$ snapshots — epoch={epoch}", fontsize=13, y=1.01)

    row_labels = [r"Predicted $\phi$", r"True $\phi$", r"Pointwise rel. error"]
    for r, lbl in enumerate(row_labels):
        axes2[r, 0].set_ylabel(lbl, fontsize=10)

    for col, ti in enumerate(snap_idx):
        t_val  = t_ref[ti]
        p_pred = phi_pred[ti].T          # transpose → (ny, nx) for imshow
        p_true = phi_true[ti].T

        # Row 0: predicted phi
        im0 = axes2[0, col].imshow(p_pred, origin="lower",
                                    vmin=0, vmax=1, cmap="RdBu_r", aspect="equal")
        axes2[0, col].set_title(f"t = {t_val:.0f}", fontsize=9)
        axes2[0, col].set_xlabel("x"); axes2[0, col].set_ylabel("y")
        plt.colorbar(im0, ax=axes2[0, col], fraction=0.046, pad=0.04)

        # Row 1: true phi (show only where data exist; else grey)
        if t_has_data[ti]:
            im1 = axes2[1, col].imshow(p_true, origin="lower",
                                        vmin=0, vmax=1, cmap="RdBu_r", aspect="equal")
            plt.colorbar(im1, ax=axes2[1, col], fraction=0.046, pad=0.04)
        else:
            axes2[1, col].text(0.5, 0.5, "no data",
                               ha="center", va="center", transform=axes2[1, col].transAxes)
            axes2[1, col].set_axis_off()
        axes2[1, col].set_title(f"t = {t_val:.0f}", fontsize=9)

        # Row 2: pointwise relative error
        if t_has_data[ti]:
            pt_rel = np.abs(p_pred - p_true) / (np.abs(p_true) + 1e-10)
            im2 = axes2[2, col].imshow(pt_rel, origin="lower",
                                        cmap="hot_r", aspect="equal")
            plt.colorbar(im2, ax=axes2[2, col], fraction=0.046, pad=0.04)
        else:
            axes2[2, col].text(0.5, 0.5, "no data",
                               ha="center", va="center", transform=axes2[2, col].transAxes)
            axes2[2, col].set_axis_off()
        axes2[2, col].set_title(f"t = {t_val:.0f}", fontsize=9)

    fig2.tight_layout()
    plotutil.savefig(fig2, "phi_{:05d}".format(frame), printf=printlog)
    plt.close(fig2)


def report_func(problem, state, epoch, cbinfo):
    domain = problem.domain
    extra  = problem.extra
    args   = extra.args

    # 1. Existing phi relative error
    phi_pred = np.array(domain.field(state, "phi"))
    phi_true = np.array(extra.imp_phi)
    mask     = np.array(extra.imp_mask)
    mean_xyt, _, _ = _phi_rel_err(phi_pred, phi_true, mask)

    # 2. Calculate relative error of the non-ideal derivative over phi
    phi_test = np.linspace(0.01, 0.99, 100).astype(domain.dtype)
    phi_test_cast = domain.cast(phi_test)
    
    net = state.fields["chi_net"]
    chi_true_cast = domain.cast(args.chi_true)
    _, df_learned = eval_nonideal_term(domain, net, phi_test_cast, chi_true_cast)
    df_learned = np.array(df_learned).flatten()
    
    # Calculate the true analytical derivative
    true_df = args.chi_true * (1.0 - 2.0 * phi_test)
    
    # Mean pointwise relative error (adding 1e-8 to avoid division by zero at phi=0.5)
    df_rel_err = np.mean(np.abs(df_learned - true_df) / (np.abs(true_df) + 1e-8))

    # 3. Print out the metrics
    printlog("epoch={:}, phi_rel_err={:.4e}, df_dphi_rel_err={:.4e}".format(
        epoch, mean_xyt, df_rel_err))


def history_func(problem, state, epoch, history, cbinfo):
    domain = problem.domain
    extra  = problem.extra
    args   = extra.args
    
    # 1. Phi Error
    phi_pred = np.array(domain.field(state, "phi"))
    phi_true = np.array(extra.imp_phi)
    mask     = np.array(extra.imp_mask)
    mean_xyt, _, _ = _phi_rel_err(phi_pred, phi_true, mask)

    # 2. Derivative Error
    phi_test = np.linspace(0.01, 0.99, 100).astype(domain.dtype)
    phi_test_cast = domain.cast(phi_test)
    
    net = state.fields["chi_net"]
    chi_true_cast = domain.cast(args.chi_true)
    _, df_learned = eval_nonideal_term(domain, net, phi_test_cast, chi_true_cast)
    df_learned = np.array(df_learned).flatten()
    
    true_df = args.chi_true * (1.0 - 2.0 * phi_test)
    df_rel_err = np.mean(np.abs(df_learned - true_df) / (np.abs(true_df) + 1e-8))

    # 3. Save to history
    history.append("rel_err_phi_xyt", mean_xyt)
    history.append("df_dphi_rel_err", df_rel_err)


def get_imposed_mask(args, valid_mask):
    rng = np.random.default_rng(1) 
    imp_mask = np.zeros_like(valid_mask)
    
    if args.n_imp_t > 0: # Uniformly Distributed Time Slices
        
        valid_t_indices = np.where(np.any(valid_mask > 0.5, axis=(1, 2)))[0]
        total_valid_t = len(valid_t_indices)
        
        if total_valid_t == 0:
            return imp_mask
        
        n_t = min(args.n_imp_t, total_valid_t)
        step = max(1, total_valid_t // (n_t-1))
        
        idx = np.arange(0, step * n_t, step)
        selected_t = valid_t_indices[idx]
        
        # Apply mask to all spatial points within the selected time slices
        for ti in selected_t:
            imp_mask[ti, :, :] = valid_mask[ti, :, :]
            
    else: # Scattered Random Points
        valid_indices = np.argwhere(valid_mask > 0.5)
        total_valid = len(valid_indices)
        
        if total_valid == 0:
            return imp_mask
            
        nimp = min(args.nimp, total_valid)
        
        perm = rng.permutation(total_valid)
        selected_idx = valid_indices[perm[:nimp]]
        
        imp_mask[tuple(selected_idx.T)] = 1.0
        
    return imp_mask


def load_fipy_data(args):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(args.data_path, "data.pkl")
    
    # Resolve relative paths gracefully
    if not os.path.exists(full_path):
        p1 = os.path.abspath(os.path.join(script_dir, '..', args.data_path, "data.pkl"))
        p2 = os.path.abspath(os.path.join(script_dir, args.data_path, "data.pkl"))
        if os.path.exists(p1): full_path = p1
        elif os.path.exists(p2): full_path = p2
    
    printlog(f"--> Attempting to load data from: {full_path}")
    
    with open(full_path, 'rb') as f:
        data = pickle.load(f)
        
    phi_array = data["fields"]["u"][0]  # Shape: (nx, ny, nt)
    t_array = data["fields"]["u"][1]    # Shape: (nt,)

    phi_array = np.transpose(phi_array, (2, 0, 1)) # Shape: (nt, nx, ny)
    args.duration = float(t_array[-1])

    printlog("Mapping FiPy sparse data to ODIL uniform constant dt grid...")
    t_odil = np.linspace(0.0, t_array[-1], args.Nt)
    
    # 1. Create a smooth initial guess for the solver###########################
    # interp_func = CubicSpline(t_array, phi_array, axis=0, extrapolate=True)
    # phi_init = interp_func(t_odil)
    phi_init = phi_array.copy()
    tolerance = 1e-8
    phi_init = np.clip(phi_init, tolerance, 1.0 - tolerance)
    
    # 2. Base mask tracking where any Fipy data successfully mapped
    imp_phi = np.zeros_like(phi_init)
    valid_mask = np.zeros_like(phi_init)
    
    for i, t_true in enumerate(t_array):
        if t_true <= args.duration:
            idx = np.argmin(np.abs(t_odil - t_true))
            valid_mask[idx, :, :] = 1.0
            safe_true_phi = np.clip(phi_array[i, :, :], tolerance, 1.0 - tolerance)
            imp_phi[idx, :, :] = safe_true_phi
            
    # 3. Add Noise if requested
    if args.add_noise:
        rng = np.random.default_rng(1)
        noise_matrix = rng.normal(loc=0.0, scale=args.noise, size=imp_phi.shape)
        imp_phi = imp_phi + noise_matrix
        imp_phi = np.clip(imp_phi, tolerance, 1.0 - tolerance)
    
    # [Inside load_fipy_data, right after imp_mask is created]
    imp_mask = get_imposed_mask(args, valid_mask)
    imp_phi = imp_phi * imp_mask
    
    if args.n_imp_t > 0:
        n_slices = len(np.unique(np.where(imp_mask > 0.5)[0]))
        printlog(f"--> Imposing data across {n_slices} random time slices (Total spatial points: {int(np.sum(imp_mask))}).")
    else:
        printlog(f"--> Imposing data at {int(np.sum(imp_mask))} scattered points across the spatiotemporal domain.")
        
    printlog(f"odil time: {t_odil}")
    printlog(f"Fipy time: {t_array}")
    printlog(f"difference time: {np.abs(np.array(t_odil) - np.array(t_array))}")
    return phi_init, imp_phi, imp_mask, t_odil


def make_problem(args):
    dtype = np.float64 if args.double else np.float32
    
    phi_init, imp_phi, imp_mask, t_ref = load_fipy_data(args)

    # ODIL domain construction explicitly bounding x and y limits
    domain = odil.Domain(
        cshape=(args.Nt, args.nx, args.ny),
        dimnames=("t", "x", "y"),
        lower=(0.0, 0.0, 0.0),
        upper=(args.duration, args.xmax, args.ymax),
        multigrid=args.multigrid,
        mg_interp=args.mg_interp,
        mg_nlvl=args.nlvl,
        dtype=dtype
    )
    
    # Initialize the learnable parameter as an odil.Array
    state = odil.State(
        fields={
            "chi_net": domain.make_neural_net([1] + args.arch_chi + [1]), 
            "phi": domain.cast(phi_init),
            "mu": domain.cast(np.zeros_like(phi_init))  # NEW: Initialize auxiliary field for mu
        }
    )
    state = domain.init_state(state)
    
    extra = argparse.Namespace()
    extra.args = args
    extra.phi_init = phi_init[0]
    extra.imp_phi = domain.cast(imp_phi)
    extra.imp_mask = domain.cast(imp_mask)
    extra.imp_size = np.sum(imp_mask)
    
    problem = odil.Problem(operator_odil, domain, extra)
    
    return problem, state


def plot_final_errors(args, problem, state):
    domain = problem.domain
    extra = problem.extra
    phi_pred = np.array(domain.field(state, "phi"))
    phi_true = np.array(extra.imp_phi)
    mask     = np.array(extra.imp_mask)

    _, mean_per_t, t_has_data = _phi_rel_err(phi_pred, phi_true, mask)

    Nt = phi_pred.shape[0]
    t_ref = np.linspace(0.0, args.duration, Nt)
    t_data_vals = t_ref[t_has_data]
    err_data    = mean_per_t[t_has_data]

    if t_data_vals.size > 0:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.semilogy(t_data_vals, err_data, marker="o", ms=4, lw=2, color="darkorange")
        ax.set_title(r"Final $\phi$ relative error (mean over x,y) vs $t$")
        ax.set_xlabel("Time  t")
        ax.set_ylabel("Mean relative error")
        ax.grid(True, ls=":", alpha=0.7)
        fig.tight_layout()
        plotutil.savefig(fig, "final_phi_rel_err_t", printf=printlog)
        plt.close(fig)


def export_nn_model(domain, state, args, filename="final_chi_net.pkl"):
    
    # 1. Target the specific neural network in the state
    net = state.fields["chi_net"]
    
    # 2. Extract the raw TensorFlow tensors
    arrays = domain.arrays_from_field(net)
    
    # 3. Use ODIL's native utility to safely evaluate the symbolic tensors into NumPy arrays
    weights_and_biases = []
    for w in arrays:
        # Unwrap the ODIL array object if necessary, then evaluate
        tensor = w.tensor if hasattr(w, 'tensor') else w
        val = domain.mod.numpy(tensor)
        weights_and_biases.append(val)
    
    # 4. Package the data
    model_data = {
        "arch_chi": args.arch_chi,
        "weights_and_biases": weights_and_biases,
        "chi_true": args.chi_true,
        "epsilon": args.epsilon,
        "D": args.D
    }
    
    # 5. Save to the output directory
    with open(filename, 'wb') as f:
        pickle.dump(model_data, f)
        
    printlog(f"--> Exported portable NN model to {filename}")


def evaluate_anchored_f_np(phi_val, domain, state, args):
    """Bridge function to evaluate ODIL neural net from SciPy floats"""
    net = state.fields["chi_net"]
    chi_true_cast = domain.cast(args.chi_true)
    phi_cast = domain.cast(np.array([phi_val], dtype=domain.dtype))
    
    f_anchored, df_anchored = eval_nonideal_term(domain, net, phi_cast, chi_true_cast)
    
    # Extract native Python floats
    f_anchored_val = float(np.array(f_anchored)[0])
    df_anchored_val = float(np.array(df_anchored)[0])
    
    # Add the analytical ideal component
    p = max(min(phi_val, 1.0 - 1e-12), 1e-12)
    f_ideal = p * np.log(p) + (1.0 - p) * np.log(1.0 - p)
    df_ideal = np.log(p) - np.log(1.0 - p)
    
    return f_ideal + f_anchored_val, df_ideal + df_anchored_val


def coexistence_residuals(u, domain, state, args):
    u1, u2 = u
    phi1 = 1.0 / (1.0 + np.exp(-u1))
    phi2 = 1.0 / (1.0 + np.exp(-u2))
    
    f1, df1 = evaluate_anchored_f_np(phi1, domain, state, args)
    f2, df2 = evaluate_anchored_f_np(phi2, domain, state, args)
    
    res_slope = df1 - df2
    res_intercept = (f1 - phi1 * df1) - (f2 - phi2 * df2)
    return res_slope, res_intercept


def objective_function(u, domain, state, args):
    res_slope, res_intercept = coexistence_residuals(u, domain, state, args)
    
    phi1 = 1.0 / (1.0 + np.exp(-u[0]))
    phi2 = 1.0 / (1.0 + np.exp(-u[1]))
    
    loss = res_slope**2 + res_intercept**2
    
    # Anti-collapse penalty
    gap = abs(phi1 - phi2)
    if gap < 0.2:
        loss += 1000.0 * (0.2 - gap)**2
        
    return loss


def find_tangent_points(domain, state, args):
    printlog("Searching for common tangent points natively using trained NN...")
    
    # Map starting guesses (0.05 and 0.95) to unbounded u-space
    u_init = [np.log(0.05 / 0.95), np.log(0.95 / 0.05)]
    
    solution = minimize(
        objective_function, 
        u_init, 
        args=(domain, state, args), 
        method='L-BFGS-B'
    )
    
    phi_1 = 1.0 / (1.0 + np.exp(-solution.x[0]))
    phi_2 = 1.0 / (1.0 + np.exp(-solution.x[1]))
    
    if phi_1 > phi_2:
        phi_1, phi_2 = phi_2, phi_1
        
    f1, df1 = evaluate_anchored_f_np(phi_1, domain, state, args)
    f2, df2 = evaluate_anchored_f_np(phi_2, domain, state, args)
    
    res_slope = df1 - df2
    res_intercept = (f1 - phi_1 * df1) - (f2 - phi_2 * df2)
    
    printlog("="*45)
    if abs(phi_1 - phi_2) < 0.1:
        printlog(" WARNING: TANGENT SOLVER COLLAPSED. Network may have learned a convex curve.")
    else:
        printlog(" ASYMMETRIC COMMON TANGENT POINTS FOUND")
        
    printlog("="*45)
    printlog(f"  Phi 1 : {phi_1:.6f}")
    printlog(f"  Phi 2 : {phi_2:.6f}")
    printlog("-" * 45)
    printlog("Verification (Residuals should be close to 0):")
    printlog(f"  Slope Difference      : {res_slope:.6e}")
    printlog(f"  Intercept Difference  : {res_intercept:.6e}")
    printlog(f"  Minimizer Success     : {solution.success}")
    printlog("="*45)

    
def main():
    args = parse_args()
    odil.setup_outdir(args)
    
    problem, state = make_problem(args)
    
    callback = odil.make_callback(
        problem, args, 
        plot_func=plot_func, 
        report_func=report_func, 
        history_func=history_func
    )
    
    printlog("Starting optimization to infer constant 'chi'...")
    odil.optimize(args, args.optimizer, problem, state, callback)

    plot_final_errors(args, problem, state)
    
    export_nn_model(problem.domain, state, args, "final_chi_net.pkl")
    
    # NEW: Find the common tangent points dynamically using the current state
    find_tangent_points(problem.domain, state, args)

if __name__ == "__main__":
    main()