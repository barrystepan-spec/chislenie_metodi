# jacobi_iteration: решения заданий
# студент: Степан

import numpy as np
import matplotlib.pyplot as plt


def jacobi(A, b, eps=1e-10, max_iter=1000):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n)
    diag = np.diag(A)
    journal = []
    for k in range(1, max_iter + 1):
        x_new = (b - A @ x + diag * x) / diag
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)
        journal.append({"iter": k, "residual": residual})
        if step < eps or residual < eps:
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"

print("--- ЗАДАЧА 1: Уравнение Пуассона ---")

for n in [20, 50]:
    h = 1.0 / (n + 1)
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 2 / h**2
        if i > 0: A[i, i-1] = -1 / h**2
        if i < n - 1: A[i, i+1] = -1 / h**2
    
    b = np.ones(n)
    
    print(f"\nСетка n={n}:")

    dom = True
    for i in range(n):
        if abs(A[i, i]) <= np.sum(np.abs(A[i])) - abs(A[i, i]):
            dom = False
    print(f"Строгое диагональное преобладание: {dom}")
    
    x, journal, status = jacobi(A, b, eps=1e-8, max_iter=50000)
    
    x_i = np.linspace(h, 1 - h, n)
    u_exact = x_i * (1 - x_i) / 2
    max_err = np.max(np.abs(x - u_exact))
    
    print(f"Итераций: {len(journal)}, Статус: {status}, Макс. ошибка: {max_err:.3e}")
    
    # График
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(x_i, u_exact, 'k-', label='Точное')
    plt.plot(x_i, x, 'ro', markersize=3, label='Якоби')
    plt.title(f"Решение (n={n})")
    plt.legend()
    plt.grid()
    
    plt.subplot(1, 2, 2)
    plt.semilogy([r["iter"] for r in journal], [r["residual"] for r in journal])
    plt.title(f"Невязка (n={n})")
    plt.grid()
    plt.show()


def jacobi(A, b, eps=1e-10, max_iter=200):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n)
    diag = np.diag(A)
    journal = []
    for k in range(1, max_iter + 1):
        x_new = (b - A @ x + diag * x) / diag
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)
        journal.append({"iter": k, "residual": residual})
        if step < eps or residual < eps:
            return x_new, journal, "ok"
        if residual > 1e6: 
            return x_new, journal, "diverged"
        x = x_new
    return x, journal, "max_iter"

print("\n--- ЗАДАЧА 2: Граница сходимости ---")
b = np.array([1, 1], dtype=float)
alphas = [0.5, 0.8, 0.9, 0.99, 1.01, 1.1, 1.5]

print(f"{'alpha':<6} | {'Статус':<10} | {'Итераций':<10} | {'Невязка'}")
print("-" * 45)

for alpha in alphas:
    A = np.array([[1, alpha], [alpha, 1]], dtype=float)
    x, journal, status = jacobi(A, b, eps=1e-10, max_iter=200)
    print(f"{alpha:<6} | {status:<10} | {len(journal):<10} | {journal[-1]['residual']:.2e}")


alphas_plot = np.linspace(0.01, 1.99, 100)
rhos = [abs(np.max(np.linalg.eigvals(np.eye(2) - np.linalg.inv(np.diag(np.diag(A))) @ A))) 
        for alpha in alphas_plot 
        for A in [np.array([[1, alpha], [alpha, 1]], dtype=float)]]

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(alphas_plot, rhos)
plt.axhline(1, color='r', linestyle='--')
plt.title("Спектральный радиус от alpha")
plt.grid()

plt.subplot(1, 2, 2)
for alpha in [0.99, 1.01]:
    A = np.array([[1, alpha], [alpha, 1]], dtype=float)
    _, journal, _ = jacobi(A, b, eps=1e-10, max_iter=50)
    plt.semilogy([r["iter"] for r in journal], [r["residual"] for r in journal], label=f'alpha={alpha}')
plt.title("Невязка (log)")
plt.legend()
plt.grid()
plt.show()