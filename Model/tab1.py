import numpy as np
import physics
from tabbase import build_plot_tab


def build_tab(notebook, P_0_psi, P_e_psi, T_0, I, a, r, D, font_param, L=1.0, n=2):
    P_0 = P_0_psi * physics.PSI
    P_e = P_e_psi * physics.PSI

    def compute(v):
        F = physics.required_thrust(v["I [kg*m^2]"], v["a [rad/s^2]"], v["r [m]"], v["n thrusters"])
        F = F / physics.ETA_F   # size the flow for the real (lossy) nozzle, same as the Bell Nozzle tab
        D_m = v["D [mm]"] / 1000
        s = physics.solve_flow(F, D_m, v["L [m]"], P_0, P_e, T_0)
        text = ""
        #text = (f"Angular acceleration: {v['a [rad/s^2]']:.2f} rad/s²\n"
         #       f"Moment of inertia: {v['I [kg*m^2]']:.2f} kg·m²\n"
         #       f"Thrust per thruster: {F:.2f} N\n"
         #       f"Thrusters firing: {v['n thrusters']:g}")
        ok = s["feasible"]
        if not ok.any():
            d_min = physics.min_diameter(F, v["L [m]"], np.array(P_0.max()), P_e, T_0)
            #text += (f"\nInfeasible: pipe chokes below {F:.1f} N\n"
             #        f"Need D ≥ {d_min * 1000:.1f} mm at {P_0_psi.max():.0f} psi")
        elif not ok.all():
            # text += f"\nFeasible only for P0 ≥ {P_0_psi[ok].min():.0f} psi"
            pass
        return s["m_dot"], text

    return build_plot_tab(
        notebook, "Mass Flow Rate", P_0_psi,
        {"I [kg*m^2]": I, "a [rad/s^2]": a, "r [m]": r, "n thrusters": n, "D [mm]": D * 1000, "L [m]": L},
        compute, font_param,
        plot_title="Required Mass Flow Rate vs. Initial Pressure",
        xlabel="Initial Pressure (P0) [psi]",
        ylabel="Mass Flow Rate ($\\dot{m}$) [kg/s]",
        curve_label="Mass Flow Rate", color="blue")
