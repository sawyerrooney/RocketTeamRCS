import physics
from tabbase import build_plot_tab


def build_tab(notebook, P_0_psi, P_e_psi, T_0, I, a, r, D, font_param, L=1.0, n=2):
    P_0 = P_0_psi * physics.PSI
    P_e = P_e_psi * physics.PSI

    def compute(v):
        F = physics.required_thrust(v["I [kg*m^2]"], v["a [rad/s^2]"], v["r [m]"], v["n thrusters"])
        s = physics.solve_flow(F, v["D [mm]"] / 1000, v["L [m]"], P_0, P_e, T_0)
        text = "" if s["feasible"].any() else f"Infeasible: pipe cannot give {F:.1f} N"
        return s["dTdL"], text

    return build_plot_tab(
        notebook, "Temperature Drop", P_0_psi,
        {"I [kg*m^2]": I, "a [rad/s^2]": a, "r [m]": r, "n thrusters": n, "D [mm]": D * 1000, "L [m]": L},
        compute, font_param,
        plot_title="Temperature Drop Per Length vs. Initial Pressure",
        xlabel="Initial Pressure (P0) [psi]",
        ylabel="Temperature Drop Per Length (TDPL) [K/m]",
        curve_label="Temperature Drop Per Length", color="red")
