import numpy as np
import matplotlib.pyplot as plt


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

    print("\nBest estimate after {} iterations: x = {:.6f}".format(max_iterations, midpoint))
    return midpoint, max_iterations


def plot_bisection(f, a, b, root):
    x = np.linspace(a - 1, b + 1, 400)
    y = [f(xi) for xi in x]

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, color='royalblue', linewidth=2, label='f(x)')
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
    print("We will solve f(x) = 0")
    print("Example equation: x^3 - x - 2")
    print("")

    def f(x):
        return x**3 - x - 2

    a = float(input("Enter left boundary (a): "))
    b = float(input("Enter right boundary (b): "))

    result = bisection(f, a, b)

    if result:
        root, iterations = result
        plot_bisection(f, a, b, root)


run_bisection()
