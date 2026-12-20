# pr10
import numpy as np
import matplotlib.pyplot as plt

def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    diag = np.diag(A)
    journal = []
    
    for k in range(1, max_iter + 1):
        x_new = (b - A @ x + diag * x) / diag
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)
        journal.append({"iter": k, "residual": residual, "step": step})
        
        if step < eps or residual < eps:
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"

b = np.array([6, 25, -11], dtype=float)
matrices = {
    "A1": np.array([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], dtype=float),
    "A2": np.array([[5, -1, 2], [-1, 6, -1], [2, -1, 5]], dtype=float),
    "A3": np.array([[3, -1, 2], [-1, 4, -1], [2, -1, 3]], dtype=float)
}

print(f"{'Матрица':<8} | {'Стр':<4} | {'|a_ii|':<8} | {'Сумма':<8} | {'Доминирует':<10} | {'Итераций'}")
print("-" * 75)

results = {}
for name, A in matrices.items():
    n = len(A)
    is_dom = True
    for i in range(n):
        diag = abs(A[i, i])
        off = np.sum(np.abs(A[i])) - diag
        dom = diag > off
        is_dom = is_dom and dom
        print(f"{name:<8} | {i+1:<4} | {diag:<8.1f} | {off:<8.1f} | {str(dom):<10}", end="")
        if i == 0:
            x, journal, status = jacobi(A, b)
            rho = max(abs(np.linalg.eigvals(np.eye(n) - np.linalg.inv(np.diag(np.diag(A))) @ A)))
            results[name] = journal
            print(f" | {len(journal)}")
        else:
            print()

plt.figure(figsize=(10, 6))
for name, journal in results.items():
    iters = [r["iter"] for r in journal]
    residuals = [r["residual"] for r in journal]
    plt.semilogy(iters, residuals, marker='o', label=name)

plt.xlabel("Итерация")
plt.ylabel("Невязка (log)")
plt.title("Сходимость метода Якоби для разных матриц")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print("\nСпектральный радиус (rho) и теоретическая оценка итераций:")
for name, A in matrices.items():
    n = len(A)
    D_inv = np.linalg.inv(np.diag(np.diag(A)))
    B_J = np.eye(n) - D_inv @ A
    rho = max(abs(np.linalg.eigvals(B_J)))
    x, journal, _ = jacobi(A, b)
    
    theo_iters = np.log(1e-10) / np.log(rho) if rho < 1 else float('inf')
    print(f"{name}: rho = {rho:.4f}, фактических итераций = {len(journal)}, теоретически = {theo_iters:.1f}")