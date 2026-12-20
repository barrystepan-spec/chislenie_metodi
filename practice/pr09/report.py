# pr09
import numpy as np

def print_matrix(A, b, title=""):
    if title: print(f"\n{title}")
    for i in range(len(A)):
        row = " ".join(f"{A[i][j]:8.3f}" for j in range(len(A)))
        print(f"[ {row} | {b[i]:8.3f} ]")

def gauss(A, b, eps=1e-12, pivot=True, verbose=True):
    A = [row[:] for row in A]
    b = b[:]
    n = len(A)
    swaps = 0
    
    if verbose: print_matrix(A, b, "Исходная матрица [A | b]")
        
    for k in range(n):
        if pivot:
            max_row = max(range(k, n), key=lambda i: abs(A[i][k]))
            if abs(A[max_row][k]) < eps: 
                raise ValueError("Матрица вырождена")
            if max_row != k:
                A[k], A[max_row] = A[max_row], A[k]
                b[k], b[max_row] = b[max_row], b[k]
                swaps += 1
                if verbose: 
                    print(f"\nШаг {k+1}: перестановка строк {k+1} и {max_row+1}")
                    print_matrix(A, b)
        elif abs(A[k][k]) < eps:
            raise ValueError("Нулевой ведущий элемент")

        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            if abs(factor) < eps: continue
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print(f"R{i+1} = R{i+1} - ({factor:.3f})·R{k+1}")
                print_matrix(A, b)

    x = [0.0] * n
    if verbose: print("\nОбратный ход:")
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
        if verbose: print(f"x{i+1} = {x[i]:.4f}")
        
    return x, swaps

print("="*50)
print("ЗАДАЧА 1")
print("="*50)
A1 = [[1, 2, 3, 4], [2, 3, 4, 1], [3, 4, 1, 2], [4, 1, 2, 3]]
b1 = [30, 25, 24, 27]

print(f"det(A) = {np.linalg.det(A1):.4f}")
print(f"cond(A) = {np.linalg.cond(A1):.2e}")

print("\n--- Без выбора ведущего ---")
x1, _ = gauss(A1, b1, pivot=False, verbose=False)
print(f"Решение: {[round(v, 4) for v in x1]}")

print("\n--- С выбором ведущего ---")
x2, swaps = gauss(A1, b1, pivot=True, verbose=True)
print(f"Решение: {[round(v, 4) for v in x2]}, перестановок: {swaps}")

x_np = np.linalg.solve(A1, b1)
print(f"\nNumPy: {x_np}")

print("\nСравнение результатов:")
print(f"{'Метод':<20} | {'Решение':<25} | {'Совпадает с NumPy'}")
print("-" * 65)
print(f"{'Без pivoting':<20} | {str([round(v, 4) for v in x1]):<25} | {np.allclose(x1, x_np)}")
print(f"{'С pivoting':<20} | {str([round(v, 4) for v in x2]):<25} | {np.allclose(x2, x_np)}")