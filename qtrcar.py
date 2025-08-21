import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

ms_default = 185        # Sprung mass (kg)
mu_default = 15         # Unsprung mass (kg)
ks_default = 50000      # Spring stiffness (N/m)
cs_default = 5000       # Spring damping (N*s/m)
kt_default = 250000     # Tire stiffness (N/m)

def simulate(t, road_input, ms=ms_default, mu=mu_default, ks=ks_default, cs=cs_default, kt=kt_default):
    """Simulate the quarter-car model.

    Args:
        t (array): Time points at which to evaluate the solution.
        road_input (function): Function that returns the road displacement at a given time.
        ms (float): Sprung mass (kg).
        mu (float): Unsprung mass (kg).
        ks (float): Spring stiffness (N/m).
        cs (float): Spring damping (N*s/m).
        kt (float): Tire stiffness (N/m).

    Returns:
        tuple: Time points and solution array.
    """

    def quarter_car(t, y):
        xs, xsd, xu, xud = y

        xr = road_input(t)

        xsdd = (-cs * (xsd - xud) -ks * (xs - xu)) / ms
        xudd = (-cs * (xud - xsd) -ks * (xu - xs) -kt * (xu - xr)) / mu

        return [xsd, xsdd, xud, xudd]

    y0 = [0.0, 0.0, 0.0, 0.0]
    sol = solve_ivp(quarter_car, [t[0], t[-1]], y0, t_eval=t)

    return sol.t, sol.y

def sweep(param, values, t, road_input):
    """Sweep a parameter over a range of values and simulate the quarter-car model.

    Args:
        param (str): Parameter to sweep.
        values (list): List of values to sweep.
        t (array): Time points at which to evaluate the solution.
        road_input (function): Function that returns the road displacement at a given time.

    Returns:
        list: List of results for each value.
    """
    results = []
    for value in values:
        result = simulate(t, road_input, **{param: value})
        results.append(result)
    return results

def plot_sweep(param, values, t, road_input):
    """Plot the results of a parameter sweep.

    Args:
        param (str): Parameter to sweep.
        values (list): List of values to sweep.
        t (array): Time points at which to evaluate the solution.
        road_input (function): Function that returns the road displacement at a given time.
    """
    results = sweep(param, values, t, road_input)
    for i, value in enumerate(values):
        t, y = results[i]
        xs, xsd, xu, xud = y
        plt.plot(t, xs, label=f'{param}={value}')

    road_vals = [road_input(t) for t in t]
    plt.plot(t, road_vals, label='Road')
    plt.xlabel('Time (s)')
    plt.ylabel('Displacement (m)')
    plt.legend()
    plt.show()

def road(t):
    if t > 0.75:
        return 0.05
    elif t > 0.5:
        return 0.025 * np.sin(4 * np.pi * (t - 0.625)) + 0.025
    else:
        return 0

t_span = np.linspace(0, 2, 500)

plot_sweep('cs', [2000, 5000, 10000], t_span, road)
