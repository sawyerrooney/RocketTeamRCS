import numpy as np

PSI = 6894.76                     # Pa per psi
K = 1.4                           # Ratio of specific heats (N2)
R_UNIVERSAL = 8.3144626           # J/(mol*K)
M_N2 = 0.0280134                  # kg/mol
R_S = R_UNIVERSAL / M_N2          # Specific gas constant [J/(kg*K)]
MU = 1.78e-5                      # Dynamic viscosity [Pa*s]
ROUGHNESS = 1.5e-6                # Absolute pipe roughness [m]
_TINY = 1e-6
ETA_F = 0.96                      # Thrust efficiency (divergence + friction losses); shared by all tabs


def required_thrust(I, alpha, r, n_thrusters=1):
    return I * alpha / (n_thrusters * r)


def exit_velocity(P_0, P_e, T_0, k=K, R_s=R_S):
    ratio = np.minimum(P_e / np.maximum(P_0, 1e-9), 1.0)
    return np.sqrt(2 * k / (k - 1) * R_s * T_0 * (1 - ratio ** ((k - 1) / k)))


def friction_factor(Re, D, roughness=ROUGHNESS):
    Re_safe = np.maximum(Re, 1e-6)
    f_laminar = 64.0 / Re_safe
    inv_sqrt_f = -1.8 * np.log10((roughness / (3.7 * D)) ** 1.11 + 6.9 / Re_safe)
    f_turbulent = 1.0 / inv_sqrt_f ** 2
    return np.where(Re_safe < 2300, f_laminar, f_turbulent)


def _flow_function(M, k=K):
    return M * (1 + (k - 1) / 2 * M ** 2) ** (-(k + 1) / (2 * (k - 1)))


def fanno_fn(M, k=K):
    M2 = M ** 2
    return (1 - M2) / (k * M2) + (k + 1) / (2 * k) * np.log((k + 1) * M2 / (2 + (k - 1) * M2))


def fanno_T_ratio(M, k=K):
    return (k + 1) / (2 + (k - 1) * M ** 2)


def fanno_P_ratio(M, k=K):
    return np.sqrt((k + 1) / (2 + (k - 1) * M ** 2)) / M


def _bisect(func, lo, hi, n=60):
    lo = np.array(lo, float)
    hi = np.array(hi, float)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        positive = func(mid) > 0
        lo = np.where(positive, mid, lo)
        hi = np.where(positive, hi, mid)
    return 0.5 * (lo + hi)


def _scale(D, P_0, T_0, k=K, R_s=R_S):
    return np.pi * D ** 2 / 4 * P_0 * np.sqrt(k / (R_s * T_0))


def _friction_for(M, D, scale, k=K, mu=MU):
    m = scale * _flow_function(M, k)
    return friction_factor(4 * m / (np.pi * D * mu), D)


def max_inlet_mach(D, L, P_0, T_0, k=K, R_s=R_S, mu=MU):
    scale = _scale(D, P_0, T_0, k, R_s)
    slack = lambda M: fanno_fn(M, k) - _friction_for(M, D, scale, k, mu) * L / D
    return _bisect(slack, np.full(np.shape(P_0), _TINY), np.ones(np.shape(P_0)))


def pipe_from_inlet_mach(M1, D, L, P_0, T_0, k=K, R_s=R_S, mu=MU):
    scale = _scale(D, P_0, T_0, k, R_s)
    m_dot = scale * _flow_function(M1, k)
    f = _friction_for(M1, D, scale, k, mu)

    fn_out = np.maximum(fanno_fn(M1, k) - f * L / D, 0.0)
    M2 = _bisect(lambda M: fanno_fn(M, k) - fn_out, M1, np.ones(np.shape(M1)))

    stag1 = 1 + (k - 1) / 2 * M1 ** 2
    T1 = T_0 / stag1
    P1 = P_0 / stag1 ** (k / (k - 1))
    T2 = T1 * fanno_T_ratio(M2, k) / fanno_T_ratio(M1, k)
    P2 = P1 * fanno_P_ratio(M2, k) / fanno_P_ratio(M1, k)
    P_02 = P2 * (1 + (k - 1) / 2 * M2 ** 2) ** (k / (k - 1))   # stagnation P at pipe exit
    return {"M1": M1, "M2": M2, "m_dot": m_dot, "f": f,
            "T1": T1, "T2": T2, "P1": P1, "P2": P2, "P_02": P_02,
            "dPdL": (P1 - P2) / L, "dTdL": (T1 - T2) / L}


def _thrust(state, P_e, T_0, k=K, R_s=R_S):
    return state["m_dot"] * exit_velocity(state["P_02"], P_e, T_0, k, R_s)


def max_thrust(D, L, P_0, P_e, T_0):
    M1 = max_inlet_mach(D, L, P_0, T_0)
    return _thrust(pipe_from_inlet_mach(M1, D, L, P_0, T_0), P_e, T_0)


def solve_flow(F, D, L, P_0, P_e, T_0):
    D = max(D, 1e-6)
    L = max(L, 1e-6)
    P_0 = np.asarray(P_0, float)
    M1_max = max_inlet_mach(D, L, P_0, T_0)
    feasible = _thrust(pipe_from_inlet_mach(M1_max, D, L, P_0, T_0), P_e, T_0) >= F

    def short(M1):                      # positive while thrust is still below F
        return F - _thrust(pipe_from_inlet_mach(M1, D, L, P_0, T_0), P_e, T_0)

    M1 = _bisect(short, np.full(P_0.shape, _TINY), M1_max)
    state = pipe_from_inlet_mach(M1, D, L, P_0, T_0)
    out = {key: np.where(feasible, val, np.nan) for key, val in state.items()}
    out["feasible"] = feasible
    return out


def min_diameter(F, L, P_0, P_e, T_0, lo=1e-3, hi=0.2):
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if max_thrust(mid, L, np.array(P_0, float), P_e, T_0) >= F:
            hi = mid
        else:
            lo = mid
    return hi

def optimal_area_ratio(p_t, P_e, k=K):
    # p_t/p_e = (1 + (k-1)/2 Me^2)^(k/(k-1))  ->  solve for Me
    Me2 = 2 / (k - 1) * ((p_t / P_e) ** ((k - 1) / k) - 1)
    Me = np.sqrt(np.maximum(Me2, 1.0))      # converging nozzle can't exceed Me = 1 at throat
    return (1 / Me) * (2 / (k + 1) * (1 + (k - 1) / 2 * Me ** 2)) ** ((k + 1) / (2 * (k - 1)))
