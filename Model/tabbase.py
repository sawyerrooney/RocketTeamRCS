import numpy as np
import tkinter as tk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


def build_plot_tab(notebook, tab_title, x, params, compute, font_param,
                   plot_title, xlabel, ylabel, curve_label, color):

    frame = tk.Frame(notebook)
    notebook.add(frame, text=tab_title)

    x_min, x_max = float(np.min(x)), float(np.max(x))
    fig, ax = plt.subplots(figsize=(8, 5))
    line, = ax.plot(x, [float("nan")] * len(x), color=color, linestyle="-",
                    linewidth=2, label=curve_label)
    ax.set_title(plot_title, fontsize=font_param[1])
    ax.set_xlabel(xlabel, fontsize=font_param[1])
    ax.set_ylabel(ylabel, fontsize=font_param[1])
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right", fontsize=font_param[1])
    note = ax.text(0.98, 0.78, "", transform=ax.transAxes, ha="right",
                   va="top", fontsize=font_param[1] - 6)

    canvas = FigureCanvasTkAgg(fig, master=frame)
    canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    control_frame = tk.Frame(frame)
    control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=15, pady=15)

    values = dict(params)
    entries = {}

    def update_graph():
        y, text = compute(values)
        line.set_ydata(y)
        note.set_text(text)
        # The x range is fixed to the P_0 range defined in main.py; only y rescales.
        # (relim ignores NaN points, so letting x autoscale would shrink it to the
        # feasible region, or collapse it when nothing is feasible.)
        ax.set_xlim(x_min, x_max)
        if np.isfinite(y).any():
            ax.relim()
            ax.autoscale_view(scalex=False)
        else:
            ax.set_ylim(0, 1)
        canvas.draw()

    status = tk.Label(control_frame, text="", font=("Arial", 12), fg="red")

    def apply_button_action():
        try:
            for key, entry in entries.items():
                text = entry.get().strip()
                if text:
                    values[key] = float(text)
        except ValueError:
            status.config(text="Enter numbers only")
            return
        status.config(text="")
        update_graph()

    for key, value in values.items():
        tk.Label(control_frame, text=f"{key}:", font=font_param).pack(pady=(5, 0))
        entry = tk.Entry(control_frame, width=12, font=font_param)
        entry.insert(0, str(value))
        entry.pack(pady=(0, 5))
        entries[key] = entry

    tk.Button(control_frame, text="Apply change", command=apply_button_action,
              font=font_param).pack(pady=20)
    status.pack()

    update_graph()
    return frame