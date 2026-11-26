import matplotlib
matplotlib.use("TkAgg")
import numpy as np
import tkinter as tk
from tkinter import ttk

import tab1
import tab2
import tab3
import tab4
import tab5

P_0_psi = np.linspace(100, 300, 800)   # Stagnation pressure at pipe inlet [psi, absolute]
P_e_psi = 14.696                      # Exit (ambient) pressure [psi, absolute]
T_0 = 293.15                          # Stagnation temperature [K]
D = 6.85e-3                           # Pipe diameter [m]
L = 1.0                               # Feed-pipe length from regulator to nozzle [m]
n_thrusters = 2                       # Thrusters firing together as a couple (1 = single thruster)

# Estimated from: https://docs.google.com/document/d/1Kn9jA45WNULgqrYJ1jx2tWRjOavJP1J3EPbKoyFlS2I/edit?tab=t.0
I = 14.33                             # Moment of inertia [kg*m^2]
a = 1.0                               # Angular acceleration [rad/s^2]
r = 0.635                             # Moment arm from center of mass [m]

font_param = ("Arial", 20)            # Universal font parameter

root = tk.Tk()
root.title("Flow Rate Optimizer")
root.geometry("1100x800")

style = ttk.Style()
style.configure("TNotebook.Tab", padding=[20, 10], font=font_param)

notebook = ttk.Notebook(root)
notebook.pack(fill=tk.BOTH, expand=True)

for tab in (tab1, tab2, tab3, tab4, tab5):
    tab.build_tab(notebook, P_0_psi=P_0_psi, P_e_psi=P_e_psi, T_0=T_0,
                  I=I, a=a, r=r, D=D, font_param=font_param, L=L, n=n_thrusters)

root.mainloop()
