# Poisson equation example.

import argparse
import pickle
import os

import matplotlib.pyplot as plt
import numpy as np
from plot_field_updated import main as plot_field_func
from plot_train_updated import main as plot_train_func

import odil
from odil import plotutil, printlog
"""
Should follow drichet boundary conditions on the unit cube [0,1]ⁿ, and have a known analytical solution.
osc       : u = sin(π(kx)**2)·sin(πy)
hat       : u = (4x(1-x)·4y(1-y))^(4) / (1 + (4x(1-x)·4y(1-y))^(4))^(1/4)
periodic  : u = sin(2πx)sin(2πy)
poly      : u = 16x(1-x)y(1-y)
mixed1    : u = 4sin(2πx)y(1-y)
mixed2    : u = 16x(1-x)y(1-y)(sin(2π(kx)**2) + y**2)
pow       : u = 16x(1-x)y(1-y)(x**(4*y))
pow2      : u = 4x(1-x)y(1-y)((x+1)**(4/(y+1)))
cosx_siny : u = cos(πx)sin(πy)

"""


def get_ref_u(name, args, domain, xw=None):
    xw = domain.points() if xw is None else xw
    pi = 3.141592653589793

    if name == "hat":
        p = 4
        u = np.prod([(1 - x) * x * 4 for x in xw], axis=0)
        u = (u**p / (1 + u**p)) ** (1 / p)

    elif name == "osc":
        k = args.osc_k
        x, y = xw
        u = np.sin(pi * (k * x) ** 2) * np.sin(pi * y)

    elif name == "periodic":
        x, y = xw
        u = np.sin(2 * pi * x) * np.sin(2 * pi * y)

    elif name == "poly":
        x, y = xw
        u = 25 * x * (1 - x) * y * (1 - y)

    elif name == "mixed1":
        x, y = xw
        u = np.sin(2 * pi * x) * 5 * y * (1 - y)
    elif name == "mixed2":
        x, y = xw
        k = args.osc_k
        u = 16 * x * (1 - x) * y * (1 - y) * (np.sin(2 * pi * (k * x) ** 2) + y**2)
    elif name == "pow":
        x, y = xw
        u = 16 * x * (1 - x) * y * (1 - y) * (x**(4*y))
    elif name == "pow2":
        x, y = xw
        u = 4 * x * (1 - x) * y * (1 - y) * ((x+1)**(4/(y+1)))
    elif name == "cosx_siny":
        x, y = xw
        u = np.cos(pi * x) * np.sin(pi * y)

    else:
        raise ValueError("Unknown name=" + name)

    return u



def get_ref_rhs(name, args, domain):
    xw = domain.points()
    pi = 3.141592653589793

    if name == "osc":
        cos, sin = np.cos, np.sin
        k = args.osc_k
        x, y = xw
        fu = (
            ((-4 * k**4 * pi**2 * x**2) - pi**2) * sin(k**2 * pi * x**2)
            + 2 * k**2 * pi * cos(k**2 * pi * x**2)
        ) * sin(pi * y)

    else:
        raise ValueError("Unknown name=" + name)

    return fu



def split_wm_wp(st, dirs):
    q = st[0]
    qwm = [st[2 * i + 1] for i in dirs]
    qwp = [st[2 * i + 2] for i in dirs]
    return q, qwm, qwp


def apply_bc_u_mod(st, iw, nw, dirs, mod, ref_u=None):
    "Applies zero-Dirichlet boundary conditions."
    q, qwm, qwp = split_wm_wp(st, dirs) # q is the center field, qwm and qwp are the "minus" and "plus" shifted fields in each direction
    zero = mod.cast(0, q.dtype)
    for i in dirs:
        extrap = odil.core.extrap_quadh 
        qm = mod.where(iw[i] == 0, extrap(qwp[i], q, zero), qwm[i])
        qp = mod.where(iw[i] == nw[i] - 1, extrap(qwm[i], q, zero), qwp[i])
        qwm[i], qwp[i] = qm, qp
    for i in dirs: 
        st[2 * i + 1] = qwm[i]
        st[2 * i + 2] = qwp[i]


def apply_bc_u_mod_manufactured(st, iw, nw, dirs, mod, ref_u_wall=None, ref=None):
    """ 
    Need to add field at boundary for manufactured solution (add them to extra.ref_u)
    then use extrapolation to get the ghost value outside the boundary
    which is needed for the second derivative at the boundary.
    """
    q, qwm, qwp = split_wm_wp(st, dirs) # q is the center field, qwm and qwp are the "minus" and "plus" shifted fields in each direction
    zero = mod.cast(0, q.dtype)
    for i in dirs:
        extrap = odil.core.extrap_quadh 
        qm = mod.where(iw[i] == 0, extrap(qwp[i], q, ref_u_wall if ref_u_wall is not None else zero), qwm[i])
        qp = mod.where(iw[i] == nw[i] - 1, extrap(qwm[i], q, ref_u_wall if ref_u_wall is not None else zero), qwp[i])
        qwm[i], qwp[i] = qm, qp
    for i in dirs: 
        st[2 * i + 1] = qwm[i]
        st[2 * i + 2] = qwp[i]

def apply_bc_cosx_siny(st, iw, nw, dirs, mod):
    """ 
    Applying Drichlet BCs at y = 0, 1
    and Neumann BCs at x = 0, 1
    """
    q, qwm, qwp = split_wm_wp(st, dirs) # q is the center field, qwm and qwp are the "minus" and "plus" shifted fields in each direction
    zero = mod.cast(0, q.dtype)
    for i in dirs:
        if i == 0: # Neumann BCs at x=0,1
            extrap = odil.core.extrap_quadh 
            qm = mod.where(iw[i] == 0, q, qwm[i])
            qp = mod.where(iw[i] == nw[i] - 1, q, qwp[i])
        elif i == 1: # Dirichlet BCs at y=0,1
            extrap = odil.core.extrap_quadh 
            qm = mod.where(iw[i] == 0, extrap(qwp[i], q, zero), qwm[i])
            qp = mod.where(iw[i] == nw[i] - 1, extrap(qwm[i], q, zero), qwp[i])
        elif i >= 2:
            raise ValueError("Only 2D case supported for cosx_siny ref solution.")
        qwm[i], qwp[i] = qm, qp
    for i in dirs: 
        st[2 * i + 1] = qwm[i]
        st[2 * i + 2] = qwp[i]

def apply_bc(st, iw, nw, dirs, mod, ref_u_wall=None, ref=None):
    if(ref != "cosx_siny"):
        apply_bc_u_mod_manufactured(st, iw, nw, dirs, mod, ref_u_wall=ref_u_wall)
    else:
        apply_bc_cosx_siny(st, iw, nw, dirs, mod)


def get_discrete_rhs(u, u_wall, domain, mod, ref=None):
    ndim = domain.ndim
    dirs = range(ndim)
    dw = domain.step()
    iw = domain.indices()
    nw = domain.size()
    u_st = [None] * (2 * ndim + 1)
    u_st[0] = u
    for i in dirs:
        u_st[2 * i + 1] = mod.roll(u, 1, i)
        u_st[2 * i + 2] = mod.roll(u, -1, i)
    # apply_bc_u_mod(u_st, iw, nw, dirs, mod, ref_u=u)
    # apply_bc_u_mod_manufactured(u_st, iw, nw, dirs, mod, ref_u_wall=u_wall, ref=ref)
    apply_bc(u_st, iw, nw, dirs, mod, ref_u_wall=u_wall, ref=ref)
    u, uwm, uwp = split_wm_wp(u_st, dirs)
    u_ww = [(uwp[i] - 2 * u + uwm[i]) / dw[i] ** 2 for i in dirs]
    fu = sum(u_ww)
    return fu


def operator(ctx):
    domain = ctx.domain
    extra = ctx.extra
    args = extra.args
    mod = domain.mod
    ndim = domain.ndim
    dirs = range(ndim)
    dw = ctx.step()
    iw = ctx.indices()
    nw = ctx.size()

    def stencil_var(key):
        st = [ctx.field(key)]
        for i in dirs:
            w = [-1 if j == i else 0 for j in dirs]
            st.append(ctx.field(key, *w))
            w = [1 if j == i else 0 for j in dirs]
            st.append(ctx.field(key, *w))
        return st

    u_st = stencil_var("u")
    # apply_bc_u_mod(u_st, iw, nw, dirs, mod=mod, ref_u=extra.ref_u)
    # apply_bc_u_mod_manufactured(u_st, iw, nw, dirs, mod=mod, ref_u_wall=extra.ref_u_wall, ref=args.ref)
    apply_bc(u_st, iw, nw, dirs, mod=mod, ref_u_wall=extra.ref_u_wall, ref=args.ref)
    u, uwm, uwp = split_wm_wp(u_st, dirs)
    u_ww = [(uwp[i] - 2 * u + uwm[i]) / dw[i] ** 2 for i in dirs]
    fu = sum(u_ww) - extra.rhs
    res = [fu]

    if args.mgloss:
        from functools import partial

        restrict = partial(odil.core.restrict_to_coarser, loc="c" * ndim, mod=mod)
        for _ in range(args.mgloss):
            fu = restrict(fu)
            res += [fu]
    return res


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ndim", type=int, choices=[1, 2, 3, 4, 5, 6], default=2, help="Space dimension")
    parser.add_argument("--N", type=int, default=32, help="Grid size")
    parser.add_argument("--cellbased", type=int, default=1, help="Cell-based fields")
    parser.add_argument("--dump_xmf", type=int, default=0, help="Dump XMF+RAW files")
    parser.add_argument("--plot", type=int, default=0, help="Enable plotting")
    parser.add_argument("--ref", type=str, default="hat", choices=("hat", "osc", "periodic" ,"poly", "mixed1", "mixed2", "pow", "cosx_siny"), help="Reference solution")
    # parser.add_argument("--ref", type=str, default="osc", choices=("hat", "osc"), help="Reference solution")
    parser.add_argument(
        "--rhs", type=str, default="discrete", choices=("discrete", "exact"), help="Reference right-hand side"
    )
    parser.add_argument("--osc_k", type=float, default=2, help="Parameter for ref='osc'")
    parser.add_argument("--mgloss", type=int, default=0, help="Use multigrid norm with mgloss terms in loss")
    odil.util.add_arguments(parser)
    odil.linsolver.add_arguments(parser)

    parser.set_defaults(frames=4, report_every=100, history_every=10, plot_every=100, history_full=50)

    parser.set_defaults(optimizer="lbfgs")
    parser.set_defaults(multigrid=1)
    # parser.set_defaults(multigrid=0)
    parser.set_defaults(lr=0.005)
    parser.set_defaults(double=1)
    # parser.set_defaults(epochs=1000) # For Adam, Mgloss, 2D.
    # parser.set_defaults(ref="hat")
    # parser.set_defaults(ref="osc")
    # parser.set_defaults(ref="periodic")
    # parser.set_defaults(ref="poly")
    # parser.set_defaults(ref="mixed1")
    # parser.set_defaults(ref="mixed2")
    # parser.set_defaults(ref="pow")
    # parser.set_defaults(ref="pow2")
    parser.set_defaults(ref="cosx_siny")
    parser.set_defaults(outdir="odil-main-runs/runs_poisson/out_poisson_{}" .format(parser.parse_args().ref))
    return parser.parse_args()


def write_field(u, name, path, domain, cellbased):
    ndim = domain.ndim
    dw = domain.step()
    axes = tuple(reversed(range(ndim)))
    u = np.transpose(u, axes)
    odil.write_raw_with_xmf(u, path, spacing=dw, name=name, cell=cellbased)


def plot_func(problem, state, epoch, frame, cbinfo):
    domain = problem.domain
    mod = domain.mod
    extra = problem.extra
    args = extra.args
    if args.frames == 0 and frame is not None:
        # Only plot the last frame.
        return
    ndim = domain.ndim
    key = "u"
    paths = []
    suff = "" if frame is None else "_{:05d}".format(frame)
    if args.plot and ndim == 1:
        x = domain.points(0)
        fig, ax = plt.subplots()
        u = domain.field(state, key)
        ax.plot(x, u, label="epoch {:}".format(epoch))
        ax.plot(x, extra.ref_u, label="reference")
        ax.set_ylim(0, 1)
        ax.set_xlabel("x")
        ax.set_ylabel("u")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        plotutil.savefig(fig, "u" + suff, pad_inches=0.01)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(x, extra.rhs)
        ax.set_xlabel("x")
        ax.set_ylabel("rhs")
        plotutil.savefig(fig, "rhs" + suff, pad_inches=0.01)
        plt.close(fig)
    
    
    if args.dump_xmf and ndim in [2, 3]:
        u = domain.field(state, key)
        path = key + "{}.xdmf2".format(suff)
        write_field(u, key, path, domain, args.cellbased)
        paths.append(path)

    if args.dump_data:
        x = domain.points()
        u = domain.field(state, key)
        path = "data{}.pickle".format(suff)
        d = dict()
        d["x"] = x
        d["u"] = u
        d["ref_u"] = extra.ref_u
        d["rhs"] = extra.rhs
        d = odil.core.struct_to_numpy(mod, d)
        with open(path, "wb") as f:
            pickle.dump(d, f)
        paths.append(path)
    printlog(" ".join(paths))

    if ndim == 2:
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        u = domain.field(state, key)
        ref = extra.ref_u

        # Guard against zero reference values
        u = np.asarray(u)
        ref = np.asarray(ref)
        # rel_error = np.abs((u - ref) / (np.abs(ref) + 1e-12))
        rel_error = ((u - ref) / (np.abs(ref) + 1e-12))
        extra.snapshots[epoch] = rel_error.copy()

        epochs_stored = sorted(extra.snapshots.keys())
        # n = len(epochs_stored)
        # fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharey=True)
        # if n == 1:
        #     axes = [axes]

        # # Symmetric log norm: handles sign + compresses large outlier epochs
        # vmax = max(np.abs(v).max() for v in extra.snapshots.values())
        # norm = mcolors.SymLogNorm(linthresh=vmax * 0.01, vmin=-vmax, vmax=vmax)

        # lo_x, hi_x = domain.lower[0], domain.upper[0]
        # lo_y, hi_y = domain.lower[1], domain.upper[1]

        # for ax, ep in zip(axes, epochs_stored):
        #     err = extra.snapshots[ep]
        #     im = ax.imshow(
        #         err.T,
        #         aspect="equal", origin="lower",
        #         extent=[lo_x, hi_x, lo_y, hi_y],
        #         cmap="RdBu_r", norm=norm,
        #     )
        #     ax.set_title(f"epoch={ep}")
        #     ax.set_xlabel("x")

        # axes[0].set_ylabel("y")

        # # Fix: attach colorbar only to the last axes, placed to its right
        # fig.colorbar(im, ax=axes[-1], label="Relative error  (u-ref)/|ref|",
        #             fraction=0.046, pad=0.04)

        # fig.suptitle(f"Relative error — ref='{args.ref}'", y=1.02)
        # fig.tight_layout()
        # path_rel = "rel_error_all.png"
        # fig.savefig(path_rel, dpi=150, bbox_inches="tight")
        # plt.close(fig)
        # printlog(path_rel)
        # #################
        n = len(epochs_stored)
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.5), sharey=True)
        if n == 1:
            axes = [axes]

        lo_x, hi_x = domain.lower[0], domain.upper[0]
        lo_y, hi_y = domain.lower[1], domain.upper[1]
        epochs_stored = sorted(extra.snapshots.keys())
        for ax, ep in zip(axes, epochs_stored):
            err = extra.snapshots[ep]
            
            # Per-subplot symmetric scale
            vmax = np.abs(err).max()
            linthresh = vmax * 0.01 if vmax > 0 else 1e-10
            norm = mcolors.SymLogNorm(linthresh=linthresh, vmin=-vmax, vmax=vmax)
            
            im = ax.imshow(
                err.T,
                aspect="equal", origin="lower",
                extent=[lo_x, hi_x, lo_y, hi_y],
                cmap="RdBu_r", norm=norm,
            )
            ax.set_title(f"epoch={ep}")
            ax.set_xlabel("x")
            
            # Individual colorbar below each subplot
            cbar = fig.colorbar(im, ax=ax, orientation="horizontal",
                                fraction=0.046, pad=0.15)
            cbar.set_label("(u-ref)/|ref|", fontsize=8)
            cbar.ax.tick_params(labelsize=7)
            # Show actual vmax in title so scale is clear
            ax.set_title(f"epoch={ep}")

        axes[0].set_ylabel("y")
        fig.suptitle(f"Relative error — ref='{args.ref}'", y=1.02)
        fig.tight_layout()
        path_rel = "rel_error_all.png"
        fig.savefig(path_rel, dpi=150, bbox_inches="tight")
        plt.close(fig)
        printlog(path_rel)


def get_error(domain, extra, state, key):
    state_u = domain.field(state, key)
    # du = state_u - extra.ref_u
    du = (state_u - extra.ref_u)/(np.abs(extra.ref_u) + 1e-12)
    return np.sqrt(np.mean(du**2))


def history_func(problem, state, epoch, history, cbinfo):
    domain = problem.domain
    extra = problem.extra
    for key in state.fields:
        error = get_error(domain, extra, state, key)
        history.append("error_" + key, error)


def report_func(problem, state, epoch, cbinfo):
    res = dict()
    domain = problem.domain
    extra = problem.extra
    for key in state.fields:
        res[key] = get_error(domain, extra, state, key)
    printlog("error: " + ", ".join("{}:{:.5g}".format(*item) for item in res.items()))


def make_problem(args):
    dtype = np.float64 if args.double else np.float32
    ndim = args.ndim
    domain = odil.Domain(
        cshape=[args.N] * ndim, dimnames=["x", "y", "z", "sx", "sy", "sz"][:ndim], multigrid=args.multigrid, dtype=dtype
    )
    if domain.multigrid:
        printlog("multigrid levels:", domain.mg_cshapes)
    mod = domain.mod
    printlog("ref:", args.ref)

    cellbased = args.cellbased
    if cellbased:
        domain.points(loc="c" * ndim)
    else:
        domain.points(loc="n" * ndim)

    # Reference solution.
    ref_u = get_ref_u(args.ref, args, domain)

    # ADDED a dedicated reference arrays explicitly on the walls for the BCs
    xw_wall = np.array(domain.points(loc="c" * ndim))
    for i in range(ndim):
        slc_lower = [slice(None)] * ndim
        slc_lower[i] = 0
        xw_wall[i][tuple(slc_lower)] = domain.lower[i]  # Snap to x=0

        slc_upper = [slice(None)] * ndim
        slc_upper[i] = -1
        xw_wall[i][tuple(slc_upper)] = domain.upper[i]  # Snap to x=1

    ref_u_wall = get_ref_u(args.ref, args, domain, xw=xw_wall)

    # Reference right-hand side.
    if args.rhs == "discrete":
        rhs = get_discrete_rhs(ref_u, ref_u_wall, domain, mod, args.ref)
    else:
        rhs = get_ref_rhs(args.ref, args, domain)

    # Initial state.
    state = odil.State()
    state.fields["u"] = None
    state = domain.init_state(state)

    extra = argparse.Namespace()
    extra.ref_u = ref_u
    extra.ref_u_wall = mod.cast(ref_u_wall, dtype) # Save wall tensor to extra
    extra.rhs = rhs
    extra.args = args
    if args.plot:
        write_field(extra.ref_u, "u", "ref_u.xdmf2", domain, cellbased)
        write_field(extra.rhs, "rhs", "rhs.xdmf2", domain, cellbased)

    extra.snapshots = {}   # store relative error per epoch
    problem = odil.Problem(operator, domain, extra)
    return problem, state


def main():
    args = parse_args()
    odil.setup_outdir(args)
    problem, state = make_problem(args)
    callback = odil.make_callback(
        problem, args, plot_func=plot_func, history_func=history_func, report_func=report_func
    )
    odil.util.optimize(args, args.optimizer, problem, state, callback)
    plot_func(problem, state, args.epochs, None, None)
    # plot_train_func(args.outdir)
    # plot_field_func(args.outdir)


if __name__ == "__main__":
    main()
