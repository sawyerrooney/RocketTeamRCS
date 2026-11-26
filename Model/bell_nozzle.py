import math
import numpy as np
from matplotlib.patches import Arc

# CODE ADAPTED FROM: https://github.com/ravi4ram/Bell-Nozzle
#
# Implemented from the technical notes "The thrust optimised parabolic nozzle"
# http://www.aspirespace.org.uk/downloads/Thrust%20optimised%20parabolic%20nozzle.pdf
#
#   Eqn 2   Re = sqrt(eps) * Rt
#   Eqn 3   LN = Lfrac * (sqrt(eps) - 1) * Rt / tan(15 deg)
#   Eqn 4   entrant arc:     x = 1.5 Rt cos(th),   y = 1.5 Rt sin(th) + 2.5 Rt     (-135 <= th <= -90)
#   Eqn 5   throat-exit arc: x = 0.382 Rt cos(th), y = 0.382 Rt sin(th) + 1.382 Rt  (-90 <= th <= theta_n - 90)
#   Eqn 6   bell (quadratic Bezier through N, Q, E):
#               x(t) = (1-t)^2 Nx + 2(1-t)t Qx + t^2 Ex,   0 <= t <= 1
#               y(t) = (1-t)^2 Ny + 2(1-t)t Qy + t^2 Ey
#   Eqn 7-9 m1 = tan(theta_n), m2 = tan(theta_e), C1 = Ny - m1 Nx, C2 = Ey - m2 Ex
#   Eqn 10  Qx = (C2 - C1)/(m1 - m2),  Qy = (m1 C2 - m2 C1)/(m1 - m2)

# wall-angle empirical data (degrees) vs. area ratio, for 60 / 80 / 90 % bells
ARATIO = [4, 5, 10, 20, 30, 40, 50, 100]
THETA_N = {60: [26.5, 28.0, 32.0, 35.0, 36.2, 37.1, 35.0, 40.0],
           80: [21.5, 23.0, 26.3, 28.8, 30.0, 31.0, 31.5, 33.5],
           # 90: [20.0, 21.0, 24.0, 27.0, 28.5, 29.5, 30.2, 32.0]}
           90: [20.0, 21.0, 24.0, 27.0, 28.5, 29.5, 30.2, 32.0]}
THETA_E = {60: [20.5, 20.5, 16.0, 14.5, 14.0, 13.5, 13.0, 11.2],
           80: [14.0, 13.0, 11.0,  9.0,  8.5,  8.0,  7.5,  7.0],
           #90: [11.5, 10.5,  8.0,  7.0,  6.5,  6.0,  6.0,  6.0]
           90: [5, 10.5,  8.0,  7.0,  6.5,  6.0,  6.0,  6.0]}
ENTRANT_ANGLE = -135.0   # [deg] up to the designer, -135 is typical


def snap_length_percent(l_percent):
    """Only 60 / 80 / 90 % bells have wall-angle data; anything else falls back to 80 %."""
    lp = int(round(l_percent))
    return lp if lp in THETA_N else 80


def find_wall_angles(ar, Rt, l_percent=80):
    """Return (nozzle length, theta_n, theta_e); angles in radians.
    Linear interpolation of the empirical table, clamped at the table ends (4 <= eps <= 100)."""
    lp = snap_length_percent(l_percent)
    Ln = lp / 100 * (math.sqrt(ar) - 1) * Rt / math.tan(math.radians(15))
    theta_n = float(np.interp(ar, ARATIO, THETA_N[lp]))
    theta_e = float(np.interp(ar, ARATIO, THETA_E[lp]))
    return Ln, math.radians(theta_n), math.radians(theta_e)


def bell_nozzle(aratio, Rt, l_percent=80, n_points=100):
    """Build the bell-nozzle contour for area ratio `aratio` and throat radius `Rt`
    (any length unit; output is in the same unit). Returns a dict with the contour
    arrays (upper half) and every intermediate quantity so they can be displayed."""
    lp = snap_length_percent(l_percent)
    Ln, theta_n, theta_e = find_wall_angles(aratio, Rt, lp)

    # throat entrant section [Eqn. 4]
    th = np.linspace(math.radians(ENTRANT_ANGLE), -math.pi / 2, n_points)
    xe = 1.5 * Rt * np.cos(th)
    ye = 1.5 * Rt * np.sin(th) + 2.5 * Rt

    # throat exit section [Eqn. 5]
    th2 = np.linspace(-math.pi / 2, theta_n - math.pi / 2, n_points)
    xe2 = 0.382 * Rt * np.cos(th2)
    ye2 = 0.382 * Rt * np.sin(th2) + 1.382 * Rt

    # bell section: points N, E [Eqn. 5, 3, 2], gradients and intercepts [Eqn. 8, 9], Q [Eqn. 10]
    Nx = 0.382 * Rt * math.cos(theta_n - math.pi / 2)
    Ny = 0.382 * Rt * math.sin(theta_n - math.pi / 2) + 1.382 * Rt
    Ex = Ln
    Ey = math.sqrt(aratio) * Rt
    m1, m2 = math.tan(theta_n), math.tan(theta_e)
    C1, C2 = Ny - m1 * Nx, Ey - m2 * Ex
    Qx = (C2 - C1) / (m1 - m2)
    Qy = (m1 * C2 - m2 * C1) / (m1 - m2)

    t = np.linspace(0, 1, n_points)                                  # [Eqn. 6]
    xb = (1 - t) ** 2 * Nx + 2 * (1 - t) * t * Qx + t ** 2 * Ex
    yb = (1 - t) ** 2 * Ny + 2 * (1 - t) * t * Qy + t ** 2 * Ey

    return {"Rt": Rt, "aratio": aratio, "l_percent": lp, "Ln": Ln,
            "Re": Ey, "theta_n": theta_n, "theta_e": theta_e,
            "N": (Nx, Ny), "Q": (Qx, Qy), "E": (Ex, Ey),
            "m1": m1, "m2": m2, "C1": C1, "C2": C2,
            "contour": (xe, ye, xe2, ye2, xb, yb)}


def _dim(ax, p1, p2, text, ha="center", va="center", dx=0.0, dy=0.0):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(lw=0.6, arrowstyle="<->"))
    ax.text((p1[0] + p2[0]) / 2 + dx, (p1[1] + p2[1]) / 2 + dy, text,
            fontsize=9, ha=ha, va=va)


def _angle_marker(ax, pt, theta, label, size):
    """Horizontal reference line, wall tangent and arc showing a wall angle at `pt`."""
    x0, y0 = pt
    ax.plot([x0, x0 + size], [y0, y0], lw=0.6, color="k", linestyle="--")
    ax.plot([x0, x0 + size * math.cos(theta)], [y0, y0 + size * math.sin(theta)], lw=0.6, color="k")
    ax.add_patch(Arc((x0, y0), 1.2 * size, 1.2 * size, theta1=0, theta2=math.degrees(theta), color="k", lw=0.8))
    ax.text(x0 + 0.75 * size, y0 + 0.12 * size, f"{label} = {math.degrees(theta):.1f}\u00b0", fontsize=9)


def plot_nozzle(ax, nz, unit="mm"):
    """Draw the nozzle described by the dict returned from bell_nozzle() onto `ax`."""
    Rt, Re, Ln = nz["Rt"], nz["Re"], nz["Ln"]
    xe, ye, xe2, ye2, xb, yb = nz["contour"]

    ax.set_aspect("equal")
    for x, y, c, name in ((xe, ye, "g", "Entrant"), (xe2, ye2, "r", "Throat exit"), (xb, yb, "b", "Bell")):
        ax.plot(x, y, lw=2.5, color=c, label=name)
        ax.plot(x, -y, lw=2.5, color=c)

    # dimensions
    _dim(ax, (xe[0], 0), (xe[0], ye[0]), f"Ri = {ye[0]:.2f}", ha="right", dx=-0.05 * Rt)
    _dim(ax, (xe[0], 0), (0, 0), f"Li = {abs(xe[0]):.2f}", va="top", dy=-0.1 * Rt)
    _dim(ax, (0, 0), (0, Rt), f"Rt = {Rt:.2f}", ha="left", dx=0.08 * Rt)
    _dim(ax, (xb[-1], 0), (xb[-1], Re), f"Re = {Re:.2f}", ha="right", dx=-0.08 * Rt)
    _dim(ax, (0, 0), (xb[-1], 0), f"Ln = {Ln:.2f}", va="top", dy=-0.1 * Rt)

    # wall angles
    _angle_marker(ax, nz["N"], nz["theta_n"], r"$\theta_n$", 0.6 * Rt)
    _angle_marker(ax, nz["E"], nz["theta_e"], r"$\theta_e$", 0.8 * Rt)

    ax.axhline(0, color="black", lw=0.5, linestyle="--")
    ax.axvline(0, color="black", lw=0.5, linestyle="--")
    ax.minorticks_on()
    ax.grid(which="major", linestyle="-", linewidth=0.5)
    ax.grid(which="minor", linestyle=":", linewidth=0.5)
    ax.set_xlabel(f"x [{unit}]")
    ax.set_ylabel(f"r [{unit}]")


def profile_points(nz, diverging_only=False):
    """Ordered wall profile (inlet -> exit) as (x, y, z, segment) rows, in the nozzle's length unit.
    x is the axial direction, y the radius, z = 0. The duplicate points where the three
    segments join are removed so the list can be fed to a single spline.

    With diverging_only=True the entrant (converging) arc is dropped and the profile starts at
    the throat itself (x = 0, y = Rt, the shared end point of the entrant arc and start of the
    throat-exit arc) and runs to the exit plane."""
    xe, ye, xe2, ye2, xb, yb = nz["contour"]
    if diverging_only:
        # xe2[0], ye2[0] is the throat point, so keep the whole throat-exit arc
        rows = [(-x, y, 0.0, "throat_exit") for x, y in zip(xe2, ye2)]
    else:
        rows = [(-x, y, 0.0, "entrant") for x, y in zip(xe, ye)]
        rows += [(-x, y, 0.0, "throat_exit") for x, y in zip(xe2[1:], ye2[1:])]
    rows += [(-x, y, 0.0, "bell") for x, y in zip(xb[1:], yb[1:])]
    return rows


UNIT_SCALE = {"mm": 1.0, "in": 1.0 / 25.4}   # multiply mm values by this to get the export unit


def export_coordinates(path, nz, unit="mm", diverging_only=False):
    """Write the wall profile to `path`, converted from mm to `unit` ("mm" or "in").
    SolidWorks reads the numbers in the PART's document units and the file carries no unit
    information, so `unit` must match the part (Tools > Options > Document Properties > Units).
       .sldcrv / .txt -> tab-separated 'x y z' rows, no header (SolidWorks Curve Through XYZ Points)
       .csv           -> header row plus a segment column (Excel, macros, other CAD)
    diverging_only=True exports only the section from the throat to the exit plane.
    Returns the number of points written."""
    k = UNIT_SCALE[unit]
    rows = profile_points(nz, diverging_only=diverging_only)
    with open(path, "w", newline="") as fh:
        if path.lower().endswith(".csv"):
            fh.write(f"x_{unit},y_{unit},z_{unit},segment\n")
            for x, y, z, seg in rows:
                fh.write(f"{x * k:.6f},{y * k:.6f},{z * k:.6f},{seg}\n")
        else:
            for x, y, z, _ in rows:
                fh.write(f"{x * k:.6f}\t{y * k:.6f}\t{z * k:.6f}\n")
    return len(rows)