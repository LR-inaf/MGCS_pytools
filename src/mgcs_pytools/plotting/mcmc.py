"""Diagnostics of the MCMC mixture fits: traces, corner plots, vector point diagrams."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from corner import corner
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from numpy.typing import ArrayLike, NDArray

from ._figure import foreground, new_figure

MAX_BAND_SAMPLES = 1000
"""Chain samples used for the model bands of the VPD marginals (a random subset)."""


# ---------------------------------------------------------------------- trace plots
def traceplots(
    chains: NDArray,
    naxes: Sequence[int] | None = None,
    useparams: ArrayLike | None = None,
    delchains: ArrayLike | None = None,
    usechains: ArrayLike | None = None,
    showdel: bool | None = None,
    burnin: int | None = None,
    labels: Sequence[str] | None = None,
    fnt: dict | None = None,
    figsize: tuple[float, float] | None = None,
    title: str = "Trace plots",
    color: str | None = None,
    colorburnin: str | None = None,
    tickoff: bool | None = None,
    kwargs: dict | None = None,
    fig: Figure | None = None,
) -> Figure:
    """Plot the trace of every walker for the parameters of an MCMC run.

    Parameters
    ----------
    chains : NDArray
        Chains with shape (ndraws, nwalkers, ndim).
    naxes : sequence of int, optional
        ``(nrows, ncols)`` of the panel grid. Default is ``(n, 1)`` for up to 6
        parameters, otherwise ``(6, n // 6 + 1)``.
    useparams : array-like of int, optional
        Parameters to plot. Default is all.
    delchains : array-like of int, optional
        Walkers to discard; drawn with swapped colors only if ``showdel`` is True.
    usechains : array-like of int, optional
        Walkers to draw. Default is all.
    showdel : bool, optional
        Also draw the discarded walkers. Default is False.
    burnin : int, optional
        Number of burn-in draws, drawn with ``colorburnin``. Default is 0.
    labels : sequence of str, optional
        Labels of the plotted parameters, written inside each panel. Default is
        ``"param <i>"``.
    fnt : dict, optional
        Font keyword arguments of labels and ticks. Default is ``{"fontsize": 9}``.
    figsize : tuple of float, optional
        Size of a new figure. Default is (6, 6).
    title : str, optional
        Title of the figure. Default is ``"Trace plots"``.
    color : str, optional
        Color of the walkers. Default is the text color of the matplotlib style (black by
        default, light with a dark style).
    colorburnin : str, optional
        Color of the burn-in. Default is ``"salmon"``.
    tickoff : bool, optional
        False shows the step axis on every panel; by default (None or True) only the bottom
        panel of each column shows it.
    kwargs : dict, optional
        Keyword arguments of :meth:`matplotlib.axes.Axes.plot`.
        Default is ``{"lw": 0.5, "ls": "-"}``.
    fig : matplotlib.figure.Figure, optional
        Empty figure to draw on. Default is None (new figure).

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the trace plots.

    Raises
    ------
    ValueError
        If ``naxes`` or ``labels`` are inconsistent with the parameters to plot.
    """
    ndraws, nwalkers, ndim = chains.shape
    walkers = np.atleast_1d(np.arange(nwalkers) if usechains is None else np.asarray(usechains))
    params = np.atleast_1d(np.arange(ndim) if useparams is None else np.asarray(useparams))
    n = len(params)
    nrows, ncols = naxes if naxes is not None else ((n, 1) if n <= 6 else (6, n // 6 + 1))
    if nrows * ncols < n:
        raise ValueError("Parameters required do not match number of axes")
    labels = list(labels) if labels is not None else [f"param {i}" for i in range(n)]
    if len(labels) != n:
        raise ValueError("labels: invalid number of labels")
    burnin = burnin or 0
    style = {"color": color or foreground(), "burn": colorburnin or "salmon"}
    line_kw = kwargs if kwargs is not None else {"lw": 0.5, "ls": "-"}

    fig = new_figure(fig, figsize=figsize or (6, 6), layout=None)
    axes = fig.subplots(nrows, ncols, squeeze=False).T.reshape(-1)
    for prm, ax in zip(params, axes):
        _draw_walkers(ax, chains[:, walkers, prm], burnin, style["color"], style["burn"], line_kw)
        if showdel and delchains is not None:
            dead = chains[:, np.atleast_1d(delchains), prm]
            _draw_walkers(ax, dead, burnin, style["burn"], style["color"], line_kw)
    font = fnt or {"fontsize": 9}
    for label, ax in zip(labels, axes):
        # name inside the panel: long names do not collide with the neighbors
        ax.text(0.01, 0.95, label, transform=ax.transAxes, ha="left", va="top", **font)
        ax.set_xlim(0, ndraws)
        ax.tick_params(labelsize=font.get("fontsize", 9))
    # step labels only on the last panel of each column (unless tickoff is False)
    used = np.zeros(nrows * ncols, dtype=bool)
    used[:n] = True
    for column in range(ncols):
        rows = [r for r in range(nrows) if used[column * nrows + r]]
        for r in rows:
            ax = axes[column * nrows + r]
            if r == rows[-1] or tickoff is False:
                ax.set_xlabel("step", **font)
            else:
                ax.tick_params(labelbottom=False)
    for ax in axes[n:]:
        fig.delaxes(ax)
    fig.suptitle(title, fontsize=2.5 * max(fig.get_size_inches()))
    return fig


def _draw_walkers(
    ax: Axes, trace: NDArray, burnin: int, color: str, color_burnin: str, line_kw: dict
) -> None:
    """Draw (ndraws, nwalkers) traces with the burn-in in a different color."""
    ndraws = trace.shape[0]
    ax.plot(np.arange(burnin, ndraws), trace[burnin:], color=color, **line_kw)
    ax.plot(np.arange(burnin), trace[:burnin], color=color_burnin, **line_kw)


# ---------------------------------------------------------------------- corner plot
def plot_corner(
    chain: NDArray,
    labels: Sequence[str] | None = None,
    quantiles: Sequence[float] = (0.16, 0.5, 0.84),
    bins: int = 20,
    truths: ArrayLike | None = None,
    title: str = "Corner plots",
    fig: Figure | None = None,
    **kwargs: Any,
) -> Figure:
    """Corner plot of an MCMC chain.

    Parameters
    ----------
    chain : NDArray
        Samples with shape (nsamples, ndim).
    labels : sequence of str, optional
        Labels of the parameters. Default is ``"C<i>"``.
    quantiles : sequence of float, optional
        Quantiles shown on the 1D histograms. Default is (0.16, 0.5, 0.84).
    bins : int, optional
        Number of bins of the histograms. Default is 20.
    truths : array-like, optional
        Reference values to overplot. Default is None.
    title : str, optional
        Title of the figure. Default is ``"Corner plots"``.
    fig : matplotlib.figure.Figure, optional
        Empty figure to draw on. Default is None (new figure).
    **kwargs
        Keyword arguments of :func:`corner.corner`.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the corner plot.
    """
    labels = list(labels) if labels is not None else [f"C{i + 1}" for i in range(chain.shape[-1])]
    fig = new_figure(fig, layout=None)
    if fig.get_layout_engine() is not None:
        fig.set_layout_engine(None)  # corner places the panels with subplots_adjust
    fig = corner(
        chain, labels=labels, quantiles=list(quantiles), bins=bins, verbose=False,
        truths=truths, show_titles=True, fig=fig, **kwargs,
    )  # fmt: skip
    fig.suptitle(title, fontsize=2.5 * max(fig.get_size_inches()))
    return fig


# ---------------------------------------------------------------------- model PDFs
def univar_norm_pdf(
    x: ArrayLike,
    mu: ArrayLike | float,
    sigma: ArrayLike | float,
    w: ArrayLike | float = 1.0,
) -> NDArray:
    """Weighted PDF of one or more univariate normal distributions.

    Parameters
    ----------
    x : array-like
        Values at which to compute the PDF, shape (Nx,).
    mu, sigma : array-like or float
        Means and standard deviations, shape (Nparams,) or scalars.
    w : array-like or float, optional
        Weights, shape (Nparams,) or scalar. Default is 1.

    Returns
    -------
    NDArray
        Shape (Nx,) if all the parameters are scalars, otherwise (Nparams, Nx).

    Raises
    ------
    ValueError
        If ``mu``, ``sigma`` and ``w`` have different lengths (and are not scalars).
    """
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    params = [np.atleast_1d(np.asarray(p, dtype=float)) for p in (mu, sigma, w)]
    n = max(p.size for p in params)
    mu_a, sigma_a, w_a = (np.full(n, p.item()) if p.size == 1 else p for p in params)
    if not (mu_a.size == sigma_a.size == w_a.size):
        raise ValueError("mu and sigma must have the same length or be scalars.")
    z = (x_arr[None, :] - mu_a[:, None]) / sigma_a[:, None]
    pdf = w_a[:, None] * np.exp(-0.5 * z**2) / (sigma_a[:, None] * np.sqrt(2.0 * np.pi))
    return pdf.ravel() if n == 1 else pdf


def _component_pdf_samples(
    x: NDArray,
    ch: NDArray,
    mupar: int,
    sigmapar: int,
    w: NDArray | None = None,
    sigma_error: ArrayLike | None = None,
) -> NDArray:
    """PDF of one component for every chain sample, broadened by the median error."""
    error = 0.0 if sigma_error is None else float(np.median(np.asarray(sigma_error, dtype=float)))
    sigma = np.sqrt(ch[:, sigmapar] ** 2 + error**2)
    weights = np.ones(ch.shape[0]) if w is None else w
    return univar_norm_pdf(x, ch[:, mupar], sigma, w=weights)


# ---------------------------------------------------------------------- VPD
def plot_vpd_and_mdist_component(
    mux: ArrayLike,
    muy: ArrayLike,
    ch: NDArray,
    membership: ArrayLike | None = None,
    ncomp: int = 1,
    par_per_comp: int = 5,
    component_labels: Sequence[str] | None = None,
    w: NDArray | None = None,
    muxpar: int = 0,
    muypar: int = 1,
    sigxpar: int = 2,
    sigypar: int = 3,
    xerror: ArrayLike | None = None,
    yerror: ArrayLike | None = None,
    vpd_xlabel: str | None = None,
    vpd_ylabel: str | None = None,
    figsize_inches: float = 8,
    figsize_wadjust: float = 0.0,
    figsize_hadjust: float = -0.6,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    membership_cmap: str = "coolwarm",
    component_colors: Sequence[Any] | None = None,
    hist_scale: str = "log",
    fig: Figure | None = None,
    show_points: bool = True,
    show_membership: bool = True,
    show_marginals: bool = True,
    show_contours: bool = False,
    rhopar: int = 4,
    contour_sigmas: Sequence[float] = (1.0, 2.0, 3.0),
) -> Figure:
    """Vector point diagram with the marginal distributions of the mixture components.

    The central panel shows the points (optionally colored by membership, with error
    bars) and, optionally, the contours of every component; the side panels show the
    histograms of the data and the 5th-95th percentile bands of each component and of
    their sum, computed from the MCMC chain. Each layer can be switched off.

    Parameters
    ----------
    mux, muy : array-like
        Values along x and y (e.g. proper motions in RA and Dec).
    ch : NDArray
        MCMC samples, shape (nsamples, ndim).
    membership : array-like, optional
        Membership probability used to color the points. Default is None.
    ncomp : int, optional
        Number of mixture components. Default is 1.
    par_per_comp : int, optional
        Number of parameters per component. Default is 5.
    component_labels : sequence of str, optional
        Labels of the components (``"SUM"`` is appended). Default is ``"C<i>"``.
    w : NDArray, optional
        Samples of the first ``ncomp - 1`` weights, shape (ncomp - 1, nsamples); the last
        weight is ``1 - w.sum(axis=0)``. Default is None: the weights are read from the
        last ``ncomp - 1`` columns of ``ch`` (the layout of
        :class:`~mgcs_pytools.mcmc.MCMCEnsembleSampler`).
    muxpar, muypar, sigxpar, sigypar : int, optional
        Columns of the first component's means and standard deviations in ``ch``.
    xerror, yerror : array-like, optional
        Measurement errors: drawn as error bars and added (median) in quadrature to the
        model widths. Default is None.
    vpd_xlabel, vpd_ylabel : str, optional
        Axis labels of the central panel.
    figsize_inches, figsize_wadjust, figsize_hadjust : float, optional
        Size of a new figure: ``(figsize_inches + wadjust, figsize_inches + hadjust)``.
    xlim, ylim : tuple of float, optional
        Limits of the central panel. Default is None.
    membership_cmap : str, optional
        Colormap of the membership. Default is ``"coolwarm"``.
    component_colors : sequence, optional
        Colors of the components. Default is the ``"Set1"`` colormap.
    hist_scale : str, optional
        Scale of the marginal PDF axes. Default is ``"log"``.
    fig : matplotlib.figure.Figure, optional
        Empty figure to draw on. Default is None (new figure).
    show_points : bool, optional
        Draw the stars. Default is True.
    show_membership : bool, optional
        Color the stars by ``membership`` and show its color bar (when given). Default is
        True.
    show_marginals : bool, optional
        Draw the side panels with the histograms and the model distributions. Default is
        True.
    show_contours : bool, optional
        Draw the contours of every component: ellipses at ``contour_sigmas`` standard
        deviations of the intrinsic distribution, from the posterior medians. Default is
        False.
    rhopar : int, optional
        Column of the first component's correlation coefficient in ``ch``. Default is 4.
    contour_sigmas : sequence of float, optional
        Levels of the contours, in standard deviations. Default is (1, 2, 3).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.

    Raises
    ------
    ValueError
        If ``component_colors`` or ``component_labels`` do not have ``ncomp`` entries.
    """
    import matplotlib as mpl

    x, y = np.asarray(mux, dtype=float), np.asarray(muy, dtype=float)
    colors = (
        list(component_colors)
        if component_colors is not None
        else [mpl.colormaps["Set1"](i) for i in range(ncomp)]
    )
    labels = (
        list(component_labels)
        if component_labels is not None
        else [f"C{i + 1}" for i in range(ncomp)]
    )
    if len(colors) != ncomp or len(labels) != ncomp:
        raise ValueError("component_colors and component_labels need one entry per component.")
    if w is None and ncomp > 1:
        w = ch[:, -(ncomp - 1) :].T

    medians = np.median(ch, axis=0)  # contours: from all the samples, before subsampling
    if ch.shape[0] > MAX_BAND_SAMPLES:  # the bands need a few hundred samples, not all
        keep = np.random.default_rng(0).choice(ch.shape[0], MAX_BAND_SAMPLES, replace=False)
        ch = ch[keep]
        w = None if w is None else w[:, keep]

    size = (figsize_inches + figsize_wadjust, figsize_inches + figsize_hadjust)
    fig = new_figure(fig, figsize=size, layout=None)
    if fig.get_layout_engine() is not None:
        fig.set_layout_engine(None)  # the marginals are attached to the VPD axes
    ax_vpd = fig.add_subplot()
    ax_vpd.set_aspect("equal", adjustable="box")
    if show_marginals:
        # marginals locked to the VPD: same length as its axes whatever the figure size
        divider = make_axes_locatable(ax_vpd)
        ax_hx = divider.append_axes("top", size="30%", pad=0.08, sharex=ax_vpd)
        ax_hy = divider.append_axes("right", size="30%", pad=0.08, sharey=ax_vpd)

    if show_points:
        shown = membership if show_membership else None
        _draw_vpd(fig, ax_vpd, x, y, shown, xerror, yerror, membership_cmap)
    else:
        ax_vpd.update_datalim(np.column_stack((x, y)))  # same limits as with the points
        ax_vpd.autoscale_view()
    if show_contours:
        for i, color in enumerate(colors):
            offset = i * par_per_comp
            mean = medians[[muxpar + offset, muypar + offset]]
            sigma = medians[[sigxpar + offset, sigypar + offset]]
            rho = float(medians[rhopar + offset])
            _draw_component_contours(ax_vpd, mean, sigma, rho, color, contour_sigmas)
    if xlim is not None:
        ax_vpd.set_xlim(xlim)
    if ylim is not None:
        ax_vpd.set_ylim(ylim)
    ax_vpd.set(xlabel=vpd_xlabel, ylabel=vpd_ylabel)
    ax_vpd.tick_params(which="both", direction="in")
    if not show_marginals:
        if show_contours:
            handles = [Line2D([0], [0], color=c, lw=2.0) for c in colors]
            ax_vpd.legend(handles, labels, loc="lower right", fontsize=8)
        return fig

    columns = (muxpar, muypar, sigxpar, sigypar)
    peak = _draw_marginals(
        ax_hx, ax_hy, x, y, ch, ncomp, par_per_comp, w, columns, (xerror, yerror), colors
    )
    handles = [Line2D([0], [0], color=c, lw=2.0) for c in colors] + [
        Line2D([0], [0], color="gray", lw=2.0)
    ]
    ax_hx.legend(handles, labels + ["SUM"], loc="upper left", ncols=2, frameon=False, fontsize=8)

    # PDF range from the highest curve: 4 decades on a log scale
    pdf_range = (peak * 1e-4, peak * 3) if hist_scale == "log" else (0.0, peak * 1.1)
    ax_hx.set(ylabel="PDF", yscale=hist_scale)
    ax_hx.set_ylim(pdf_range)
    ax_hx.tick_params(labelbottom=False)
    ax_hy.set(xlabel="PDF", xscale=hist_scale)
    ax_hy.set_xlim(pdf_range)
    ax_hy.tick_params(labelleft=False)
    for ax in (ax_hx, ax_hy):
        ax.tick_params(which="both", direction="in")
    return fig


def _draw_component_contours(
    ax: Axes,
    mean: NDArray,
    sigma: NDArray,
    rho: float,
    color: Any,
    sigmas: Sequence[float],
) -> None:
    """Ellipses of a bivariate Gaussian at the given numbers of standard deviations."""
    covariance = rho * sigma[0] * sigma[1]
    cov = np.array([[sigma[0] ** 2, covariance], [covariance, sigma[1] ** 2]])
    values, vectors = np.linalg.eigh(cov)
    angle = float(np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1])))
    major, minor = np.sqrt(np.clip(values[::-1], 0, None))
    styles = ("-", "--", ":", "-.")
    for k, n in enumerate(sigmas):
        ellipse = Ellipse(
            (float(mean[0]), float(mean[1])), 2 * n * major, 2 * n * minor, angle=angle,
            fill=False, ec=color, lw=2.0 if k == 0 else 1.5, ls=styles[k % len(styles)],
            zorder=15,
        )  # fmt: skip
        ax.add_patch(ellipse)


def _draw_vpd(
    fig: Figure,
    ax: Axes,
    x: NDArray,
    y: NDArray,
    membership: ArrayLike | None,
    xerror: ArrayLike | None,
    yerror: ArrayLike | None,
    cmap: str,
) -> None:
    """Central panel of the VPD: error bars and points (colored by membership)."""
    if xerror is not None or yerror is not None:
        ax.errorbar(
            x, y, xerr=xerror, yerr=yerror, fmt="ok", capsize=1.5, elinewidth=1.0, ms=0.0,
            alpha=0.1,
        )  # fmt: skip
    edge = foreground()  # black on light backgrounds, light on dark ones
    if membership is None:
        ax.scatter(x, y, s=15, c=edge, zorder=10)
        return
    sc = ax.scatter(
        x, y, s=15, lw=0.4, edgecolor=edge, c=np.asarray(membership), cmap=cmap, vmin=0,
        vmax=1, zorder=10,
    )  # fmt: skip
    # small color bar inside the diagram, as in the MGCS papers
    cax = inset_axes(ax, width="30%", height="3%", loc="upper left", borderpad=1.5)
    cbar = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cbar.set_label("membership", fontsize=8)
    cax.xaxis.set_label_position("top")  # keep the label off the points below
    cbar.ax.tick_params(labelsize=7)
    cax.set_zorder(20)


def _draw_marginals(
    ax_hx: Axes,
    ax_hy: Axes,
    x: NDArray,
    y: NDArray,
    ch: NDArray,
    ncomp: int,
    par_per_comp: int,
    w: NDArray | None,
    columns: tuple[int, int, int, int],
    errors: tuple[ArrayLike | None, ArrayLike | None],
    colors: Sequence[Any],
) -> float:
    """Side panels: data histograms and 5th-95th percentile bands of the model PDFs.

    Returns the highest value drawn (histograms and model bands), for the axis limits.
    """
    xs, ys = np.sort(x), np.sort(y)
    sum_x = np.zeros((ch.shape[0], xs.size))
    sum_y = np.zeros((ch.shape[0], ys.size))
    for i in range(ncomp):
        offset = i * par_per_comp
        weight = None if w is None else (1 - np.sum(w, axis=0) if i == ncomp - 1 else w[i])
        pdf_x = _component_pdf_samples(
            xs, ch, columns[0] + offset, columns[2] + offset, weight, errors[0]
        )
        pdf_y = _component_pdf_samples(
            ys, ch, columns[1] + offset, columns[3] + offset, weight, errors[1]
        )
        sum_x, sum_y = sum_x + pdf_x, sum_y + pdf_y
        ax_hx.fill_between(xs, *np.percentile(pdf_x, [5, 95], axis=0), color=colors[i])
        ax_hy.fill_betweenx(ys, *np.percentile(pdf_y, [5, 95], axis=0), color=colors[i])
    ax_hx.fill_between(xs, *np.percentile(sum_x, [5, 95], axis=0), color="gray")
    ax_hy.fill_betweenx(ys, *np.percentile(sum_y, [5, 95], axis=0), color="gray")
    hist_kw: dict[str, Any] = {
        "bins": 100,
        "density": True,
        "alpha": 0.3,
        "color": "gray",
        "histtype": "stepfilled",
        "linewidth": 1.5,
        "edgecolor": foreground(),
    }
    counts_x, *_ = ax_hx.hist(x, **hist_kw)
    counts_y, *_ = ax_hy.hist(y, orientation="horizontal", **hist_kw)
    model_peak = max(
        float(np.max(np.percentile(sum_x, 95, axis=0))),
        float(np.max(np.percentile(sum_y, 95, axis=0))),
    )
    return float(max(model_peak, np.max(counts_x), np.max(counts_y)))
