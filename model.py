import numpy as np
from scipy.integrate import solve_bvp

SWARAS = {
    "Sa": 0, "komal Re": 100, "Re": 200, "komal Ga": 300,
    "Ga": 400, "Ma": 500, "Teevra Ma": 600, "Pa": 700,
    "komal Dha": 800, "Dha": 900, "komal Ni": 1000, "Ni": 1100
}

RAGA_LIBRARY = {
    "Yaman": ["Sa","Re","Ga","Teevra Ma","Pa","Dha","Ni"],
    "Bhairav": ["Sa","komal Re","Ga","Ma","Pa","komal Dha","Ni"],
    "Kafi": ["Sa","Re","komal Ga","Ma","Pa","Dha","komal Ni"],
    "Bageshree": ["Sa","Re","komal Ga","Ma","Pa","Dha","komal Ni"],
    "Darbari": ["Sa","komal Re","komal Ga","Ma","Pa","komal Dha","komal Ni"],
    "Malkauns": ["Sa","komal Ga","Ma","komal Dha","komal Ni"],
    "Todi": ["Sa","komal Re","komal Ga","Teevra Ma","Pa","komal Dha","Ni"],
    "Desh": ["Sa","Re","Ga","Ma","Pa","Dha","Ni"],
}

# 🎯 NEW: attraction to allowed swaras
def attraction(p, allowed, sigma=40):
    diff = p[:, None] - allowed[None, :]
    return np.sum(np.exp(-(diff**2)/(2*sigma**2)), axis=1)

def d_attraction(p, allowed, sigma=40):
    diff = p[:, None] - allowed[None, :]
    val = -(diff/sigma**2)*np.exp(-(diff**2)/(2*sigma**2))
    return np.sum(val, axis=1)

def system(t, y, params):
    p, v, l1, l2 = y
    alpha, gamma, allowed = params

    u = -l2/(2*alpha)

    return np.vstack([
        v,
        u,
        gamma * d_attraction(p, allowed),  # 🔥 changed
        -l1
    ])

def bc(ya, yb, s0, sf):
    return np.array([ya[0]-s0, ya[1], yb[0]-sf, yb[1]])

def min_jerk(t, T, s0, sf):
    tau = t/T
    return s0 + (sf-s0)*(10*tau**3 - 15*tau**4 + 6*tau**5)

def solve_meend(permitted, s0, sf, T, gamma):
    allowed = permitted
    t_mesh = np.linspace(0, T, 120)

    y_init = np.zeros((4, len(t_mesh)))
    y_init[0] = min_jerk(t_mesh, T, s0, sf)

    for g in np.linspace(0, gamma, 6):
        sol = solve_bvp(
            lambda t,y: system(t,y,(1.0,g,allowed)),
            lambda ya,yb: bc(ya,yb,s0,sf),
            t_mesh,
            y_init
        )
        if sol.success:
            y_init = sol.sol(t_mesh)

    return sol