import math
import tkinter as tk
from tkinter import filedialog

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import physics
import bell_nozzle

K = physics.K
R_S = physics.R_S
CHOKED_FACTOR = (2 / (K + 1)) ** ((K + 1) / (2 * (K - 1)))   # (2/(k+1))^((k+1)/(2(k-1)))
ETA_F = physics.ETA_F                                        # thrust efficiency (divergence + friction losses), defined in physics.py
CD = 0.97                                                    # throat discharge coefficient
L_PERCENT = 90                                               # bell length as % of a 15 deg conical nozzle (60/80/90)
MIN_AREA_RATIO = 1.01                                        # below this there is no diverging bell


def exit_mach(P_02, P_e, k=K):
    """Mach number that fully expands P_02 to P_e (capped at 1: converging nozzle only)."""
    Me2 = 2 / (k - 1) * ((P_02 / P_e) ** ((k - 1) / k) - 1)
    return math.sqrt(max(Me2, 1.0))


def predicted_thrust(Rt_m, D_m, L, P_0, P_e, T_0):
    """Thrust [N] the throat as built (Rt_m) gives at pipe-inlet pressure P_0: the feed pipe and the
    choked throat must pass the same mass flow, and thrust = eta_F * mdot * v_e (same convention as design())."""
    P_0 = np.array(P_0, float)
    M1_max = physics.max_inlet_mach(D_m, L, P_0, T_0)

    def excess(M1):    # > 0 while the throat would pass more than the pipe delivers
        st = physics.pipe_from_inlet_mach(M1, D_m, L, P_0, T_0)
        return CD * math.pi * Rt_m ** 2 * st["P_02"] * math.sqrt(K / (R_S * T_0)) * CHOKED_FACTOR - st["m_dot"]

    M1 = physics._bisect(excess, np.full(P_0.shape, 1e-6), M1_max)
    st = physics.pipe_from_inlet_mach(M1, D_m, L, P_0, T_0)
    return float(ETA_F * st["m_dot"] * physics.exit_velocity(st["P_02"], P_e, T_0))


def design(v, P_e, T_0):
    """Chain: P0 -> feed-pipe solution -> P_02 -> Me -> area ratio -> throat size -> bell contour."""
    P_0 = v["P0 [psi]"] * physics.PSI
    D_m = v["D [mm]"] / 1000
    L = v["L [m]"]
    F = physics.required_thrust(v["I [kg*m^2]"], v["a [rad/s^2]"], v["r [m]"], v["n thrusters"])
    eta = ETA_F
    cd = CD
    F_ideal = F / eta             # thrust the ideal nozzle must produce so the real one gives F
    d = {"F": F, "F_ideal": F_ideal, "P_0": P_0, "feasible": False}

    s = physics.solve_flow(F_ideal, D_m, L, P_0, P_e, T_0)
    if not bool(s["feasible"]):
        d["d_min"] = physics.min_diameter(F_ideal, L, np.array(P_0, float), P_e, T_0) * 1000
        return d

    d["feasible"] = True
    d.update(M1=float(s["M1"]), M2=float(s["M2"]), m_dot=float(s["m_dot"]),
             P_02=float(s["P_02"]), f=float(s["f"]))
    d["Me"] = exit_mach(d["P_02"], P_e)
    d["eps"] = float(physics.optimal_area_ratio(d["P_02"], P_e))

    # choked throat: m_dot = A* P_02 sqrt(k/(R T0)) (2/(k+1))^((k+1)/(2(k-1)))   (T_0 is conserved in the pipe)
    d["A_t"] = d["m_dot"] / (d["P_02"] * math.sqrt(K / (R_S * T_0)) * CHOKED_FACTOR)
    d["Rt_ideal"] = math.sqrt(d["A_t"] / math.pi) * 1000    # [mm] ideal choked throat
    d["A_t_geo"] = d["A_t"] / cd                            # geometric area incl. boundary-layer blockage
    d["Rt"] = math.sqrt(d["A_t_geo"] / math.pi) * 1000      # [mm] throat radius to build
    # d["Rt"] = 2
    d["F_pred"] = predicted_thrust(d["Rt"] / 1000, D_m, L, P_0, P_e, T_0)

    if d["eps"] >= MIN_AREA_RATIO:
        d["nozzle"] = bell_nozzle.bell_nozzle(d["eps"], d["Rt"], L_PERCENT)
    return d


def build_tab(notebook, P_0_psi, P_e_psi, T_0, I, a, r, D, font_param, L=1.0, n=2):
    P_e = P_e_psi * physics.PSI
    ctrl_font = (font_param[0], 14)

    frame = tk.Frame(notebook)
    notebook.add(frame, text="Bell Nozzle")

    # ---- parameter panel (right) ----
    control_frame = tk.Frame(frame)
    control_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=15, pady=10)

    values = {"P0 [psi]": 230.0,
              "I [kg*m^2]": I, "a [rad/s^2]": a, "r [m]": r, "n thrusters": n,
              "D [mm]": D * 1000, "L [m]": L}
    entries = {}
    status = tk.Label(control_frame, text="", font=("Arial", 12), fg="red")

    # ---- plot (left) ----
    left = tk.Frame(frame)
    left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    fig = Figure(figsize=(8, 4.5))
    ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=left)

    readout = tk.Label(left, text="", font=("Consolas", 13), justify=tk.LEFT, anchor="w")
    readout.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 8))
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    current = {}   # latest design, used by the download button

    def readout_text(d):
        if not d["feasible"]:
            return (f"Infeasible: pipe chokes below {d['F_ideal']:.1f} N (ideal-nozzle thrust)\n"
                    f"Need D >= {d['d_min']:.1f} mm at {values['P0 [psi]']:.0f} psia")
        Rt = d["Rt"]
        return (f"OPTIMAL THROAT RADIUS  Rt = {Rt:.3f} mm\n"
                f"Throat diameter = {2 * Rt:.3f} mm = {2 * Rt / 25.4:.4f} in\n"
                f"(before Cd correction: {d['Rt_ideal']:.3f} mm; thrust sized for F/eta_F)\n"
                f"Ae/A* = {d['eps']:.2f}   Me = {d['Me']:.2f}   mdot = {d['m_dot'] * 1000:.1f} g/s   "
                f"P02 = {d['P_02'] / physics.PSI:.1f} psia\n"
                f"Predicted thrust (Rt = {Rt:.3f} mm, P0 = {values['P0 [psi]']:.0f} psia) = {d['F_pred']:.1f} N")

    def update_graph():
        d = design(values, P_e, T_0)
        current.clear()
        current.update(d)

        ax.clear()
        if "nozzle" in d:
            bell_nozzle.plot_nozzle(ax, d["nozzle"], unit="mm")
            ax.set_title(f"Bell Nozzle  [P0 = {values['P0 [psi]']:.0f} psi, "
                         f"$A_e/A^*$ = {d['eps']:.2f}, $R_t$ = {d['Rt']:.2f} mm]", fontsize=12)
        else:
            msg = ("Infeasible: pipe cannot give the required thrust"
                   if not d["feasible"] else "Area ratio \u2248 1: no bell needed")
            ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=14)
            ax.set_axis_off()
        fig.tight_layout()
        canvas.draw()
        readout.config(text=readout_text(d))

    def apply_button_action(event=None):
        try:
            new = {key: float(entry.get().strip()) for key, entry in entries.items()
                   if entry.get().strip()}
        except ValueError:
            status.config(text="Enter numbers only", fg="red")
            return
        if new.get("P0 [psi]", 1) <= P_e_psi:
            status.config(text=f"P0 must exceed {P_e_psi:.1f} psi", fg="red")
            return
        values.update(new)
        status.config(text="")
        update_graph()

    for key, value in values.items():
        tk.Label(control_frame, text=f"{key}:", font=ctrl_font).pack(pady=(2, 0))
        entry = tk.Entry(control_frame, width=10, font=ctrl_font)
        entry.insert(0, f"{value:g}")
        entry.bind("<Return>", apply_button_action)
        entry.pack(pady=(0, 1))
        entries[key] = entry

    export_unit = tk.StringVar(value="in")   # must match the SolidWorks part's document units
    diverging_only = tk.BooleanVar(value=False)   # export only the throat -> exit section

    def download_action():
        if "nozzle" not in current:
            status.config(text="No nozzle to export", fg="red")
            return
        path = filedialog.asksaveasfilename(
            title="Save nozzle coordinates", defaultextension=".sldcrv",
            initialfile="bell_nozzle_profile",
            filetypes=[("SolidWorks curve (.sldcrv)", "*.sldcrv"),
                       ("Text XYZ (.txt)", "*.txt"),
                       ("CSV (.csv)", "*.csv")])
        if not path:
            return
        try:
            unit = export_unit.get()
            only_div = diverging_only.get()
            count = bell_nozzle.export_coordinates(path, current["nozzle"], unit,
                                                   diverging_only=only_div)
        except OSError as err:
            status.config(text=f"Save failed: {err.strerror}", fg="red")
            return
        nz = current["nozzle"]
        k = bell_nozzle.UNIT_SCALE[unit]
        if only_div:
            msg = (f"Saved {count} points in {unit} (throat -> exit only).\n"
                   f"Part units must be {unit}. Expect in SolidWorks:\n"
                   f"throat dia {2 * nz['Rt'] * k:.4f},\n"
                   f"exit dia {2 * nz['Re'] * k:.4f} ({unit})")
        else:
            length = (nz["contour"][4][-1] - nz["contour"][0][0]) * k
            msg = (f"Saved {count} points in {unit}.\n"
                   f"Part units must be {unit}. Expect in SolidWorks:\n"
                   f"length {length:.4f}, throat dia {2 * nz['Rt'] * k:.4f},\n"
                   f"exit dia {2 * nz['Re'] * k:.4f} ({unit})")
        status.config(text=msg, fg="green")

    tk.Label(control_frame, text="P0 is absolute (psia):\npsig + 14.7", font=("Arial", 10)).pack(pady=(6, 0))
    tk.Button(control_frame, text="Apply change", command=apply_button_action,
              font=ctrl_font).pack(pady=(12, 4))
    unit_row = tk.Frame(control_frame)
    unit_row.pack(pady=(8, 0))
    tk.Label(unit_row, text="Export units:", font=("Arial", 11)).pack(side=tk.LEFT)
    for u in ("in", "mm"):
        tk.Radiobutton(unit_row, text=u, variable=export_unit, value=u,
                       font=("Arial", 11)).pack(side=tk.LEFT)
    tk.Checkbutton(control_frame, text="Diverging section only\n(throat \u2192 exit)",
                   variable=diverging_only, font=("Arial", 11)).pack(pady=(4, 0))
    tk.Button(control_frame, text="Download coordinates", command=download_action,
              font=ctrl_font).pack(pady=(4, 8))
    status.pack()

    update_graph()
    return frame