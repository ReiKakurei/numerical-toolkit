import numpy as np
import matplotlib.pyplot as plt


def euler(f, t0, y0, h, t_end):

    t_values = [t0]
    y_values = [y0]
    t = t0
    y = y0

    print("\nEuler Method:")
    print("{:<12} {:<12}".format("t", "y"))
    print("-" * 25)
    print("{:<12.4f} {:<12.6f}".format(t, y))

    while t < t_end - 1e-10:
        y = y + h * f(t, y)
        t = round(t + h, 10)
        t_values.append(t)
        y_values.append(y)
        print("{:<12.4f} {:<12.6f}".format(t, y))

    return t_values, y_values


def heun(f, t0, y0, h, t_end):

    t_values = [t0]
    y_values = [y0]
    t = t0
    y = y0

    print("\nHeun Method:")
    print("{:<12} {:<12}".format("t", "y"))
    print("-" * 25)
    print("{:<12.4f} {:<12.6f}".format(t, y))

    while t < t_end - 1e-10:
        slope_start = f(t, y)
        y_predicted = y + h * slope_start
        slope_end = f(t + h, y_predicted)
        slope_avg = (slope_start + slope_end) / 2
        y = y + h * slope_avg
        t = round(t + h, 10)
        t_values.append(t)
        y_values.append(y)
        print("{:<12.4f} {:<12.6f}".format(t, y))

    return t_values, y_values


def plot_ode(t_euler, y_euler, t_heun, y_heun, exact_f=None):

    plt.figure(figsize=(9, 5))
    plt.plot(t_euler, y_euler, 'o--', color='royalblue',
             linewidth=1.5, markersize=4, label='Euler')
    plt.plot(t_heun, y_heun, 's-', color='darkorange',
             linewidth=1.5, markersize=4, label='Heun')

    if exact_f:
        t_exact = np.linspace(t_euler[0], t_euler[-1], 300)
        y_exact = [exact_f(t) for t in t_exact]
        plt.plot(t_exact, y_exact, color='green',
                 linewidth=2, label='Exact solution')

    plt.title('Euler vs Heun Method - ODE Solver')
    plt.xlabel('t')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def run_euler_heun():
    print("\n===== Euler / Heun ODE Solver =====")
    print("Solving dy/dt = f(t, y)")
    print("Example equation: dy/dt = y  (exact solution: e^t)")
    print("")

    def f(t, y):
        return y

    def exact(t):
        return np.exp(t)

    t0    = float(input("Enter starting t value (t0): "))
    y0    = float(input("Enter initial y value  (y0): "))
    h     = float(input("Enter step size        (h) : "))
    t_end = float(input("Enter ending t value       : "))

    t_e, y_e = euler(f, t0, y0, h, t_end)
    t_h, y_h = heun(f, t0, y0, h, t_end)

    plot_ode(t_e, y_e, t_h, y_h, exact_f=exact)


run_euler_heun()
