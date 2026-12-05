from io import StringIO

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation
from numpy.typing import ArrayLike, NDArray

from ...robot.differential_drive import TRACK_WIDTH, WHEEL_RADIUS

BACKGROUND = "#f9faf9"
INK = "#182529"
MUTED = "#52646a"
GRID = "#dde6e4"
RULE = "#bdcbc9"
TEAL = "#006f64"
OCHRE = "#9b581c"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "svg.fonttype": "none",
    "svg.hashsalt": "trajectory",
}


def _style_axes(ax: Axes) -> None:
    ax.set_facecolor(BACKGROUND)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.65)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.65)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
        ax.spines[side].set_linewidth(0.65)


def telemetry_signals(
    states: ArrayLike, times: ArrayLike, goal: tuple[float, float]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return speed, yaw rate, left and right interval acceleration, and goal distance."""
    samples = np.asarray(states, dtype=float)
    time = np.asarray(times, dtype=float)
    x, y, _, right, left = samples.T
    acceleration = np.diff(np.column_stack((left, right)), axis=0) / np.diff(time)[:, None]
    return (
        WHEEL_RADIUS * (right + left) / 2.0,
        WHEEL_RADIUS * (right - left) / TRACK_WIDTH,
        acceleration,
        np.hypot(x - goal[0], y - goal[1]),
    )


def telemetry_svg(states: ArrayLike, times: ArrayLike, goal: tuple[float, float]) -> str:
    """Plot motion signals over the same timeline as the simulator playback."""
    time = np.asarray(times, dtype=float)
    speed, yaw_rate, acceleration, distance = telemetry_signals(states, time, goal)
    signals = (
        ("Forward speed (m/s)", speed, f"{speed[0]:.2f}"),
        ("Yaw rate (rad/s)", yaw_rate, f"{yaw_rate[0]:.2f}"),
        ("Wheel angular acceleration (rad/s²)", acceleration,
         f"L {acceleration[0, 0]:.1f} / R {acceleration[0, 1]:.1f}"),
        ("Distance to goal (m)", distance, f"{distance[0]:.2f}"),
    )

    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(4.8, 5.3), facecolor=BACKGROUND)
        axes = fig.subplots(4, 1, sharex=True)
        fig.subplots_adjust(left=0.132, right=0.97, bottom=0.103, top=0.939, hspace=0.53)
        title_offset = ScaledTranslation(0, 6 / 72, fig.dpi_scale_trans)

        for index, (ax, (title, values, readout)) in enumerate(zip(axes, signals, strict=True)):
            ax.set_gid(f"signal-{index}")
            _style_axes(ax)
            ax.set_title(title, loc="left", color=INK, fontsize=9.5, fontweight="bold", pad=6)
            ax.text(1, 1, readout, transform=ax.transAxes + title_offset,
                    ha="right", va="baseline", color=TEAL, fontsize=8.5,
                    fontweight="bold", gid=f"readout-{index}")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
            if values.ndim == 1:
                ax.plot(time, values, color=TEAL, linewidth=1.35)
            else:
                for signal, label, color, line in zip(
                    values.T, ("Left", "Right"), (TEAL, OCHRE), ("-", "--"), strict=True
                ):
                    ax.stairs(signal, time, baseline=None, color=color, linestyle=line,
                              linewidth=1.2, label=label, gid=f"acceleration-{label.lower()}")
                ax.legend(loc="upper right", ncols=2, fontsize=7.5, frameon=False,
                          labelcolor=MUTED, borderaxespad=0.45, columnspacing=1.3)
            ax.axvline(time[0], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)),
                       zorder=5, gid=f"cursor-{index}")

        axes[-1].set(xlim=(time[0], time[-1]), xlabel="Time (s)")
        axes[-1].xaxis.label.set(color=MUTED, fontsize=8.5)
        axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=5))
        bounds = axes[-1].get_position()
        x0, x1 = (edge * fig.get_figwidth() * 72 for edge in (bounds.x0, bounds.x1))
        buffer = StringIO()
        FigureCanvasSVG(fig).print_svg(buffer, metadata={"Title": "Motion telemetry", "Date": None})
        markup = buffer.getvalue()
        markup = markup[markup.index("<svg"):]
        return markup.replace("<svg ", f'<svg role="img" data-x0="{x0:g}" data-x1="{x1:g}" ', 1)
