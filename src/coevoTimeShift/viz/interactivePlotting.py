# src/coevoTimeShift/viz/interactivePlotting.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt


@dataclass
class InteractiveStyleState:
    labelSize: float
    tickSize: float
    legendSize: float
    lineWidth: float
    gridOn: bool
    legendVisible: bool
    titleVisible: bool


def _getLegend(ax: plt.Axes) -> Optional[plt.Legend]:
    return ax.get_legend()


def _getInitialLineWidth(ax: plt.Axes) -> float:
    lines = ax.get_lines()
    if len(lines) == 0:
        return 2.0
    return float(lines[0].get_linewidth())


def _applyState(fig: plt.Figure, state: InteractiveStyleState) -> None:
    for ax in fig.axes:
        ax.xaxis.label.set_size(state.labelSize)
        ax.yaxis.label.set_size(state.labelSize)

        # ticks no longer tied to label scaling
        ax.tick_params(axis="both", labelsize=state.tickSize)

        ax.grid(state.gridOn)

        # title toggle
        if ax.title is not None:
            ax.title.set_visible(state.titleVisible)

        leg = _getLegend(ax)
        if leg is not None:
            leg.set_visible(state.legendVisible)
            for text in leg.get_texts():
                text.set_fontsize(state.legendSize)

        for line in ax.get_lines():
            line.set_linewidth(state.lineWidth)

    fig.canvas.draw_idle()


def _promptAndSave(fig: plt.Figure) -> None:
    root = Path(__file__).resolve().parents[3]
    figDir = root / "outputs" / "figures"
    figDir.mkdir(parents=True, exist_ok=True)

    name = input("Enter filename (without extension): ").strip()
    if name == "":
        print("Save cancelled.")
        return

    pngPath = figDir / f"{name}.png"
    svgPath = figDir / f"{name}.svg"

    counter = 1
    while pngPath.exists() or svgPath.exists():
        pngPath = figDir / f"{name}_{counter}.png"
        svgPath = figDir / f"{name}_{counter}.svg"
        counter += 1

    fig.savefig(pngPath, dpi=400, transparent=True)
    fig.savefig(svgPath, transparent=True)

    print(f"Saved PNG to {pngPath}")
    print(f"Saved SVG to {svgPath}")


def attachHotkeys(
    fig: plt.Figure,
    *,
    labelStep: float = 1.0,
    legendStep: float = 1.0,
    lineStep: float = 0.3,
    minFont: float = 4.0,
    minLineWidth: float = 0.3,
) -> None:
    """
    Hotkeys:
      ] / [ : increase/decrease axis label font size
      . / , : increase/decrease legend font size
      = / - : increase/decrease line thickness
      g     : toggle grid
      l     : toggle legend
      t     : toggle title
      s     : save (png+svg, transparent)
      p     : print state
      r     : reset
      h     : help
    """

    if len(fig.axes) == 0:
        raise ValueError("Figure has no axes to control")

    ax0 = fig.axes[0]

    init = InteractiveStyleState(
        labelSize=float(ax0.xaxis.label.get_size()),
        tickSize=float(ax0.xaxis.get_ticklabels()[0].get_size()) if ax0.xaxis.get_ticklabels() else 10.0,
        legendSize=10.0,
        lineWidth=_getInitialLineWidth(ax0),
        gridOn=False,  # default OFF
        legendVisible=True,
        titleVisible=True,
    )

    leg0 = _getLegend(ax0)
    if leg0 is not None:
        init.legendVisible = bool(leg0.get_visible())
        if leg0.get_texts():
            init.legendSize = float(leg0.get_texts()[0].get_fontsize())

    state = InteractiveStyleState(**init.__dict__)

    # enforce default grid OFF immediately
    state.gridOn = False
    _applyState(fig, state)

    def clampFont(x: float) -> float:
        return max(minFont, x)

    def clampLine(x: float) -> float:
        return max(minLineWidth, x)

    def printHelp() -> None:
        print(
            "Hotkeys:\n"
            "  ]/[ : axis label size\n"
            "  ./, : legend font size\n"
            "  =/- : line thickness\n"
            "  g   : toggle grid\n"
            "  l   : toggle legend\n"
            "  t   : toggle title\n"
            "  s   : save (png+svg, transparent)\n"
            "  p   : print state\n"
            "  r   : reset\n"
            "  h   : help"
        )

    def printState() -> None:
        print(
            f"label={state.labelSize:.1f}, "
            f"legend={state.legendSize:.1f}, "
            f"lineWidth={state.lineWidth:.2f}, "
            f"gridOn={state.gridOn}, "
            f"legendVisible={state.legendVisible}, "
            f"titleVisible={state.titleVisible}"
        )

    def onKey(event) -> None:
        key = event.key

        if key == "h":
            printHelp()
            return

        if key == "p":
            printState()
            return

        if key == "r":
            state.labelSize = init.labelSize
            state.tickSize = init.tickSize
            state.legendSize = init.legendSize
            state.lineWidth = init.lineWidth
            state.gridOn = False
            state.legendVisible = init.legendVisible
            state.titleVisible = init.titleVisible
            _applyState(fig, state)
            printState()
            return

        if key == "]":
            state.labelSize = clampFont(state.labelSize + labelStep)

        elif key == "[":
            state.labelSize = clampFont(state.labelSize - labelStep)

        elif key == ".":
            state.legendSize = clampFont(state.legendSize + legendStep)

        elif key == ",":
            state.legendSize = clampFont(state.legendSize - legendStep)

        elif key == "=":
            state.lineWidth = clampLine(state.lineWidth + lineStep)

        elif key == "-":
            state.lineWidth = clampLine(state.lineWidth - lineStep)

        elif key == "g":
            state.gridOn = not state.gridOn

        elif key == "l":
            state.legendVisible = not state.legendVisible

        elif key == "t":
            state.titleVisible = not state.titleVisible

        elif key == "s":
            _promptAndSave(fig)
            return

        else:
            return

        _applyState(fig, state)

    fig.canvas.mpl_connect("key_press_event", onKey)
    printHelp()
    printState()