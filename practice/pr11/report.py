# pr11
import numpy as np
import matplotlib.pyplot as plt

def linear_interp(x_nodes, y_nodes, x):
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            t = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i])
            return y_nodes[i] + t * (y_nodes[i + 1] - y_nodes[i])
    raise ValueError(f"x={x} вне диапазона")

def lagrange(x_nodes, y_nodes, x):
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result

print("=" * 78)
print("ЗАДАЧА 1. Восстановление значений e^x по таблице (узлы 0, 1, 2, 3, 4)")
print("=" * 78)
x_table = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y_table = np.exp(x_table)
x_test = np.array([0.5, 1.5, 2.5, 3.5])
print(f"{'x':>6} | {'e^x':>10} | {'линейно':>10} | {'ошибка':>10} | {'Лагранж':>10} | {'ошибка':>10}")
for x in x_test:
    true_val = np.exp(x)
    lin = linear_interp(x_table, y_table, x)
    lag = lagrange(x_table, y_table, x)
    print(f"{x:>6.2f} | {true_val:>10.4f} | {lin:>10.4f} | {abs(lin-true_val):>10.4f} | {lag:>10.4f} | {abs(lag-true_val):>10.4f}")

x_dense = np.linspace(0, 4, 300)
plt.plot(x_dense, np.exp(x_dense), 'k--', label='e^x — истина')
plt.plot(x_dense, [linear_interp(x_table, y_table, x) for x in x_dense], 'b-', label='линейная')
plt.plot(x_dense, [lagrange(x_table, y_table, x) for x in x_dense], 'r-', label='Лагранж')
plt.plot(x_table, y_table, 'ko', label='узлы')
plt.grid(True, alpha=0.3); plt.legend()
plt.figure()

print()
print("=" * 78)
print("ЗАДАЧА 2. Феномен Рунге: f(x) = 1/(1+25x^2), равномерная сетка, [-1, 1]")
print("=" * 78)

def f(x):
    return 1.0 / (1.0 + 25.0 * x**2)

print(f"{'n':>4} | {'узлов':>6} | {'максимальная ошибка':>20}")
x_dense2 = np.linspace(-1, 1, 500)
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, n in zip(axes.flat, [4, 8, 12, 16]):
    x_nodes = np.linspace(-1, 1, n + 1)
    y_nodes = f(x_nodes)
    y_lag = np.array([lagrange(x_nodes, y_nodes, x) for x in x_dense2])
    err = np.max(np.abs(y_lag - f(x_dense2)))
    print(f"{n:>4} | {n+1:>6} | {err:>20.2f}")
    ax.plot(x_dense2, f(x_dense2), 'k--', label='истина')
    ax.plot(x_dense2, y_lag, 'r-', label='Лагранж')
    ax.plot(x_nodes, y_nodes, 'ko', label='узлы')
    ax.set_ylim(-0.6, 1.6); ax.set_title(f"n = {n}"); ax.legend(fontsize=8)
plt.suptitle('Феномен Рунге: f(x) = 1/(1+25x^2), [-1, 1]')
plt.tight_layout()
plt.show()