import numpy as np
import matplotlib.pyplot as plt


# ─────────────────────────────────────────
#  BISECTION METHOD
# ─────────────────────────────────────────

def bisection(f, a, b, tolerance=0.0001, max_iterations=50):

    if f(a) * f(b) > 0:
        print("No root found. f(a) and f(b) must have opposite signs.")
        return None

    print("\n" + "{:<12} {:<12} {:<12} {:<12} {:<12}".format(
        "Iteration", "a", "b", "Midpoint", "f(mid)"))
    print("-" * 60)

    midpoint = None
    for i in range(1, max_iterations + 1):
        midpoint = (a + b) / 2
        f_mid = f(midpoint)

        print("{:<12} {:<12.6f} {:<12.6f} {:<12.6f} {:<12.6f}".format(
            i, a, b, midpoint, f_mid))

        if abs(f_mid) < tolerance:
            print("\nRoot found: x = {:.6f} after {} iterations".format(midpoint, i))
            return midpoint, i

        if f(a) * f_mid < 0:
            b = midpoint
        else:
            a = midpoint

    print("\nBest estimate after {} iterations: x = {:.6f}".format(
        max_iterations, midpoint))
    return midpoint, max_iterations


def plot_bisection(f, a, b, root, equation):
    x = np.linspace(a - 1, b + 1, 400)
    y = [f(xi) for xi in x]

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, color='royalblue', linewidth=2, label='f(x) = {}'.format(equation))
    plt.axhline(0, color='black', linewidth=0.8)
    plt.axvline(root, color='red', linestyle='--', linewidth=1.5,
                label='Root = {:.4f}'.format(root))
    plt.scatter([root], [0], color='red', zorder=5, s=80)
    plt.title('Bisection Method - Root Finding')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def run_bisection():
    print("\n===== Bisection Method =====")
    print("Solving f(x) = 0")
    print("")
    print("Type your equation using Python syntax.")
    print("Use 'x' as the variable.")
    print("Examples:")
    print("  x**3 - x - 2")
    print("  x**2 - 4")
    print("  np.sin(x) - 0.5")
    print("")

    equation = input("Enter your equation f(x): ").strip()

    def f(x):
        return eval(equation)

    try:
        f(1.0)
    except Exception as e:
        print("\nError in equation: {}".format(e))
        print("Please check your syntax and try again.")
        return

    a = float(input("Enter left boundary  (a): "))
    b = float(input("Enter right boundary (b): "))

    result = bisection(f, a, b)

    if result:
        root, iterations = result
        plot_bisection(f, a, b, root, equation)


# ─────────────────────────────────────────
#  EULER METHOD
# ─────────────────────────────────────────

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


# ─────────────────────────────────────────
#  HEUN METHOD
# ─────────────────────────────────────────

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


def plot_ode(t_euler, y_euler, t_heun, y_heun, equation, exact_f=None):

    plt.figure(figsize=(9, 5))
    plt.plot(t_euler, y_euler, 'o--', color='royalblue',
             linewidth=1.5, markersize=4, label='Euler')
    plt.plot(t_heun, y_heun, 's-', color='darkorange',
             linewidth=1.5, markersize=4, label='Heun')

    if exact_f:
        t_exact = np.linspace(t_euler[0], t_euler[-1], 300)
        y_exact = [exact_f(ti) for ti in t_exact]
        plt.plot(t_exact, y_exact, color='green',
                 linewidth=2, label='Exact solution')

    plt.title('Euler vs Heun - dy/dt = {}'.format(equation))
    plt.xlabel('t')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def run_euler_heun():
    print("\n===== Euler / Heun ODE Solver =====")
    print("Solving dy/dt = f(t, y)")
    print("")
    print("Type your equation using Python syntax.")
    print("Use 't' and 'y' as variables.")
    print("Examples:")
    print("  y                  (dy/dt = y,  exact solution: np.exp(t))")
    print("  -2 * t * y         (dy/dt = -2ty)")
    print("  t + y              (dy/dt = t + y)")
    print("")

    equation = input("Enter your equation dy/dt = f(t,y): ").strip()

    def f(t, y):
        return eval(equation)

    try:
        f(0.0, 1.0)
    except Exception as e:
        print("\nError in equation: {}".format(e))
        print("Please check your syntax and try again.")
        return

    print("")
    print("Do you know the exact solution? (used for comparison on graph)")
    has_exact = input("Enter exact solution using 't', or press Enter to skip: ").strip()

    exact_f = None
    if has_exact:
        exact_eq = has_exact
        def exact_f(t):
            return eval(exact_eq)

    t0    = float(input("Enter starting t value (t0): "))
    y0    = float(input("Enter initial y value  (y0): "))
    h     = float(input("Enter step size        (h) : "))
    t_end = float(input("Enter ending t value       : "))

    t_e, y_e = euler(f, t0, y0, h, t_end)
    t_h, y_h = heun(f, t0, y0, h, t_end)

    plot_ode(t_e, y_e, t_h, y_h, equation, exact_f=exact_f)


# ─────────────────────────────────────────
#  MAIN MENU
# ─────────────────────────────────────────

def main():
    while True:
        print("\n")
        print("=" * 40)
        print("   NUMERICAL METHODS TOOLKIT")
        print("   Majaro Muhammad Ayinde")
        print("=" * 40)
        print("  1. Bisection Method")
        print("  2. Euler / Heun ODE Solver")
        print("  3. Exit")
        print("=" * 40)

        choice = input("Choose an option (1-3): ").strip()

        if choice == "1":
            run_bisection()
        elif choice == "2":
            run_euler_heun()
        elif choice == "3":
            print("\nGoodbye!\n")
            break
        else:
            print("\nInvalid option. Please enter 1, 2 or 3.")


main()
