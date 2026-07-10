# ODIL wave equation example for multiple manufactured solutions.(like periodic, tanh, sigmoid, etc.)

import argparse
import pickle

import numpy as np
import odil # type: ignore
from odil import printlog # type: ignore
from odil.runtime import tf # type: ignore
from odil.plot import plot_1d # type: ignore
from odil.core import extrap_quad, extrap_quadh # type: ignore


def get_exact(args, t, x):
    return get_manufactured(args, t, x), get_manufactured_ut(args, t, x)


def get_manufactured(args, t, x):
    if args.ref == "periodic":
        ii = [1, 2, 3, 4, 5]
        u = np.zeros_like(np.asarray(t) + np.asarray(x), dtype=np.float64)
        for i in ii:
            k = i * np.pi
            u += np.cos((x - t + 0.5) * k)
            u += np.cos((x + t - 0.5) * k)
        u /= 2 * len(ii)
        return u

    elif args.ref == "tanh":
        s = args.slope
        return np.tanh(s * (x - t))

    elif args.ref == "sigmoid":
        # Shifted to be zero-mean: u = sigmoid(s*(x-t)) - 0.5 centering helps with zero-Dirichlet-like BCs)
        s = args.slope
        return 1.0 / (1.0 + np.exp(-s * (x - t)))  - 0.5 

    elif args.ref == "2tanh":
        s = args.slope
        return (np.tanh(s * (x - t)) + np.tanh(s * (x + t)))/2

    elif args.ref == "2sigmoid":
        s = args.slope
        return (1.0 / (1.0 + np.exp(-s * (x - t))) + 1.0 / (1.0 + np.exp(-s * (x + t))))/2 - 0.5 

    else:
        raise ValueError(f"Unknown manufactured solution ref='{args.ref}'. "
                         f"Choose from: periodic, tanh, sigmoid, 2tanh, 2sigmoid.")


def get_manufactured_ut(args, t, x, eps=1e-7):
    """
    Returns ∂u/∂t via central finite difference.
    Used only for the initial condition u_t(t=0, x).
    A small eps (1e-7) gives O(eps^2) accuracy, which is more than sufficient
    since the overall scheme is O(h^2) in space/time.
    """
    u_fwd = get_manufactured(args, t + eps, x)
    u_bwd = get_manufactured(args, t - eps, x)
    return (u_fwd - u_bwd) / (2 * eps)


def operator_wave(ctx):
    extra = ctx.extra
    mod = ctx.mod
    args = extra.args
    dt, dx = ctx.step()
    it, ix = ctx.indices()
    nt, nx = ctx.size()
    ctx.points("x")

    def stencil_var(key):
        st = [
            ctx.field(key),
            ctx.field(key, -1, 0),
            ctx.field(key, -2, 0),
            ctx.field(key, -1, -1),
            ctx.field(key, -1, 1),
        ]
        return st

    left_utm = mod.roll(extra.left_u, 1, axis=0)
    right_utm = mod.roll(extra.right_u, 1, axis=0)

    def apply_bc_u(st):
        extrap = odil.core.extrap_quadh
        st[3] = mod.where(ix == 0, extrap(st[4], st[1], left_utm[:, None]), st[3])  #
        st[4] = mod.where(ix == nx - 1, extrap(st[3], st[1], right_utm[:, None]), st[4])  #
        return st

    u_st = stencil_var("u")
    apply_bc_u(u_st)
    u, utm, utmm, uxm, uxp = u_st

    u_t_tm = (u - utm) / dt
    u_t_tmm = (utm - utmm) / dt
    u_t_tmm = mod.where(it == 1, extra.init_ut[None, :], u_t_tmm)

    u_tt = (u_t_tm - u_t_tmm) / dt
    u_xx = (uxm - 2 * utm + uxp) / (dx**2)

    fu = u_tt - u_xx

    u0 = extra.init_u + 0.5 * dt * extra.init_ut
    fu = mod.where(it == 0, (u - u0[None, :]) * args.kimp, fu)

    res = [("fu", fu)]

    return res


def get_uut(domain, init_u, uu):

    dt = domain.step("t")
    u = uu
    utm = np.roll(u, 1, axis=0)
    utp = np.roll(u, -1, axis=0)
    utm[0, :] = extrap_quadh(utp[0, :], u[0, :], init_u)
    utp[-1, :] = extrap_quad(u[-3, :], u[-2, :], u[-1, :])
    uut = (utp - utm) / (2 * dt)
    return uut


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--Nt", type=int, default=64, help="Grid size in t")
    parser.add_argument("--Nx", type=int, default=64, help="Grid size in x")
    parser.add_argument("--ref",   type=str,   default="periodic", choices=("periodic", "tanh", "sigmoid", "2tanh", "2sigmoid"), help="'2' prefix -> symmetric, two waves in opposite directions. ")
    parser.add_argument("--slope", type=float, default=1.0, help="Front slope. Higher slope -> sharper front -> more difficult to learn.")
    parser.add_argument("--kimp", type=float, default=1.0, help="Factor to impose initial conditions, more s -> requires more kimp to enforce sharper initial condition.")

    odil.util.add_arguments(parser)
    odil.linsolver.add_arguments(parser)
    # parser.set_defaults(outdir="out_wave")
    parser.set_defaults(outdir="odil-main-runs/runs_wave/out_wave2")  # 1 -> plotting error vs t for all epochs (over x) on one figure
    # parser.set_defaults(Nt=128, Nx=128)
    parser.set_defaults(double=1)
    parser.set_defaults(multigrid=1)
    parser.set_defaults(linsolver="direct")
    parser.set_defaults(optimizer="lbfgsb")
    # parser.set_defaults(optimizer="adam")
    # parser.set_defaults(optimizer="newton")
    # parser.set_defaults(optimizer="sgd")
    # parser.set_defaults(optimizer="momentum")
    parser.set_defaults(epochs=10001)
    # parser.set_defaults(lr=0.001)
    parser.set_defaults(plotext="jpeg", plot_title=1)
    # parser.set_defaults(plot_every=500, report_every=10, history_full=5, history_every=10, frames=2)
    parser.set_defaults(plot_every=1000, report_every=100, history_full=5, history_every=100, frames=2)
    return parser.parse_args()


def plot_func(problem, state, epoch, frame, cbinfo=None):

    domain = problem.domain
    extra = problem.extra
    mod = domain.mod
    args = extra.args

    title0 = "u epoch={:05d}".format(epoch) if args.plot_title else None
    title1 = "ut epoch={:05d}".format(epoch) if args.plot_title else None
    path0 = "u_{:05d}.{}".format(frame, args.plotext)
    path1 = "ut_{:05d}.{}".format(frame, args.plotext)
    printlog(path0, path1)

    ref_u, ref_ut = extra.ref_u, extra.ref_ut

    state_u = np.array(domain.field(state, "u"))
    state_ut = get_uut(domain, extra.init_u, state_u)

    if args.dump_data:
        path = "data_{:05d}.pickle".format(frame)
        d = dict()
        d["upper"] = domain.upper
        d["lower"] = domain.lower
        d["cshape"] = domain.cshape
        d["state_u"] = state_u
        d["state_ut"] = state_ut
        d["ref_u"] = ref_u
        d["ref_ut"] = ref_ut
        d = odil.core.struct_to_numpy(mod, d)
        with open(path, "wb") as f:
            pickle.dump(d, f)

    umax = max(abs(np.max(ref_u)), abs(np.min(ref_u)))
    plot_1d(
        domain,
        extra.ref_u,
        state_u,
        path=path0,
        title=title0,
        cmap="RdBu_r",
        nslices=5,
        transpose=True,
        umin=-umax,
        umax=umax,
    )

    umax = max(abs(np.max(ref_ut)), abs(np.min(ref_ut)))
    plot_1d(
        domain,
        ref_ut,
        state_ut,
        path=path1,
        title=title1,
        cmap="RdBu_r",
        nslices=5,
        transpose=True,
        umin=-umax,
        umax=umax,
    )

    # ADDED: compute and plot error vs t for all epochs on one figure
    # # Compute per-time RMS % error (averaged over x)
    # error_vs_t = np.sqrt(np.mean(((state_u - ref_u)/ref_u) ** 2, axis=1))
    # extra.time_errors[epoch] = error_vs_t

    # # Plot t vs error for every stored epoch on one figure
    # import matplotlib.pyplot as plt
    # t1, _ = domain.points_1d()
    # # path2 = "error_t_{:05d}.{}".format(frame, args.plotext)
    # path2 = "error_t.{}".format(args.plotext)

    # # fig, ax = plt.subplots()
    # fig, ax = plt.subplots(figsize=(7, 4))

    # for ep, err in sorted(extra.time_errors.items()):
    #     ax.plot(t1, err, label=f"epoch={ep}")

    # ax.set_xlabel("t")
    # ax.set_ylabel("RMS % error over x")
    # ax.set_yscale("log") 
    # if args.plot_title:
    #     ax.set_title("Time vs Error (all epochs)")
    # ax.legend(fontsize=7, ncol=2)
    # fig.tight_layout()
    # ax.grid(True, which="both", ls="--", lw=0.5)
    # fig.savefig(path2, dpi=150, bbox_inches="tight")
    # plt.close(fig)
    # printlog(path2)
    # Store relative error snapshot (guard against divide-by-zero)
    import matplotlib.colors as mcolors
    rel_error = (state_u - ref_u) / (np.abs(ref_u) + 1e-8)  
    extra.snapshots[epoch] = rel_error

    import matplotlib.pyplot as plt
    epochs_stored = sorted(extra.snapshots.keys())
    n = len(epochs_stored)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, ep in zip(axes, epochs_stored):
        err = extra.snapshots[ep]           # (Nx, Nt)

        # Per-subplot symmetric scale
        vmax = np.abs(err).max()
        linthresh = vmax * 0.01 if vmax > 0 else 1e-10
        norm = mcolors.SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax)

        im = ax.imshow(
        err,                            # no transpose: shape (Nt, Nx) → rows=t, cols=x
        aspect="auto", origin="lower",
        extent=[domain.lower[1], domain.upper[1],   # x on x-axis
                domain.lower[0], domain.upper[0]],  # t on y-axis
        cmap="RdBu_r", norm=norm,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        ax.set_title(f"epoch={ep}\nvmax={vmax:.2e}")

        # Individual colorbar below each subplot
        cbar = fig.colorbar(im, ax=ax, orientation="horizontal",
                            fraction=0.046, pad=0.15)
        cbar.set_label("(u-ref)/|ref|", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    axes[0].set_ylabel("t")
    if args.plot_title:
        fig.suptitle("Relative error at each plot epoch", y=1.02)
    fig.tight_layout()
    path_rel = "rel_error_all.{}".format(args.plotext)
    fig.savefig(path_rel, dpi=150, bbox_inches="tight")
    plt.close(fig)
    printlog(path_rel)

def get_error(domain, extra, state, key):
    if key == "u":
        state_u = domain.field(state, key)
        ref_u = extra.ref_u
        return np.sqrt(np.mean((state_u - ref_u) ** 2))
        # return np.sqrt(np.mean(((state_u - ref_u) / ref_u) ** 2)) * 100  # Return as percentage
    return None


def history_func(problem, state, epoch, history, cbinfo):
    domain = problem.domain
    extra = problem.extra
    for key in ["u", "k"]:
        error = get_error(domain, extra, state, key)
        if error is not None:
            history.append("error_" + key, error)


def report_func(problem, state, epoch, cbinfo):
    domain = problem.domain
    extra = problem.extra
    res = dict()
    for key in ["u", "k"]:
        error = get_error(domain, extra, state, key)
        if error is not None:
            res[key] = error
    printlog("error: " + ", ".join("{}:{:.5g}".format(*item) for item in res.items()))


def make_problem(args):
    dtype = np.float64 if args.double else np.float32
    domain = odil.Domain(
        cshape=(args.Nt, args.Nx),
        dimnames=("t", "x"),
        lower=(0, -1),
        upper=(1, 1),
        multigrid=args.multigrid,
        dtype=dtype,
    )
    if domain.multigrid:
        printlog("multigrid levels:", domain.mg_cshapes)
    mod = domain.mod
    # Evaluate exact solution, boundary and initial conditions.
    tt, xx = domain.points()
    t1, x1 = domain.points_1d()
    ref_u, ref_ut = get_exact(args, tt, xx)
    left_u, _ = get_exact(args, t1, t1 * 0 + domain.lower[1])
    right_u, _ = get_exact(args, t1, t1 * 0 + domain.upper[1])
    init_u, init_ut = get_exact(args, x1 * 0 + domain.lower[0], x1)

    extra = argparse.Namespace()
    extra.time_errors = {}   # added
    extra.snapshots = {}   # store relative error per epoch

    def add_extra(d, *keys):
        for key in keys:
            setattr(extra, key, d[key])

    add_extra(locals(), "args", "ref_u", "ref_ut", "left_u", "right_u", "init_u", "init_ut")

    state = odil.State()
    state.fields["u"] = np.zeros(domain.cshape)
    state = domain.init_state(state)
    problem = odil.Problem(operator_wave, domain, extra)
    return problem, state


def main():
    args = parse_args()
    odil.setup_outdir(args)
    problem, state = make_problem(args)
    callback = odil.make_callback(
        problem, args, plot_func=plot_func, history_func=history_func, report_func=report_func
    )
    odil.util.optimize(args, args.optimizer, problem, state, callback)

    with open("done", "w"):
        pass
    # outdir = args.outdir
    # plot_train(outdir)


if __name__ == "__main__":
    main()
