# gauss_elimination: решения заданий
# студент: Степан

import numpy as np

def gauss_solve(A, b, verbose=True, eps=1e-12):

    A = [row[:] for row in A]
    b = b[:]
    n = len(A)
    swaps = 0

    if verbose:
        print_augmented(A, b, "Исходная расширенная матрица [A | b]")


    for k in range(n):

        pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
        
        if abs(A[pivot][k]) < eps:
            raise ValueError("Матрица вырождена или близка к вырожденной")


        if pivot != k:
            A[k], A[pivot] = A[pivot], A[k]
            b[k], b[pivot] = b[pivot], b[k]
            swaps += 1
            if verbose:
                print(f"\nШаг {k+1}: меняем строки {k+1} и {pivot+1}")
                print_augmented(A, b)


        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            if abs(factor) < eps:
                continue
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print(f"\nШаг {k+1}: R{i+1} = R{i+1} - ({factor:.4f}) · R{k+1}")
                print_augmented(A, b)


    x = [0.0] * n
    if verbose:
        print("\nОбратная подстановка:")
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
        if verbose:
            print(f"x{i+1} = ({b[i]:.4f} - {s:.4f}) / {A[i][i]:.4f} = {x[i]:.6f}")
    
    return x, swaps


def print_augmented(A, b, title=""):

    if title:
        print(f"\n{title}")
    n = len(A)
    for i in range(n):
        row = " ".join(f"{A[i][j]:9.4f}" for j in range(n))
        print(f"[ {row} | {b[i]:9.4f} ]")



print("="*70)
print("ЗАДАЧА 1. Система с перестановкой строк и проверкой pivoting")
print("="*70)

A1 = [
    [2, 4, -2],
    [1, 3, 1],
    [3, 5, -3]
]
b1 = [2, 7, 1]

print("\n1. Расширенная матрица [A | b]:")
print_augmented(A1, b1)

M1 = np.array(A1, dtype=float)
det_A1 = np.linalg.det(M1)
rank_A1 = np.linalg.matrix_rank(M1)
cond_A1 = np.linalg.cond(M1)
print(f"\n2. Характеристики матрицы A1:")
print(f"   det(A) = {det_A1:.4f}, rank(A) = {rank_A1}, cond(A) = {cond_A1:.4f}")
if abs(det_A1) > 1e-10:
    print("   Матрица невырождена.")
else:
    print("   Матрица вырождена!")

print("\n3. Метод Гаусса БЕЗ выбора ведущего элемента:")
try:
    x_no_piv1 = gauss_solve(A1, b1, verbose=True, eps=1e-12)
    print(f"Решение без pivoting: {[round(v, 6) for v in x_no_piv1[0]]}")
except Exception as e:
    print(f"Ошибка: {e}")

print("\n4. Метод Гаусса С частичным выбором ведущего элемента:")
x_piv1, swaps1 = gauss_solve(A1, b1, verbose=True, eps=1e-12)
print(f"Решение с pivoting: {[round(v, 6) for v in x_piv1]}")
print(f"Перестановок строк: {swaps1}")

x_np1 = np.linalg.solve(M1, np.array(b1, dtype=float))
print(f"\n5. Проверка через NumPy: {x_np1}")
print(f"Совпадает с решением без pivoting: {np.allclose(x_no_piv1[0], x_np1)}")
print(f"Совпадает с решением с pivoting: {np.allclose(x_piv1, x_np1)}")

print("\n6. Проверка подстановкой (решение с pivoting):")
for i, row in enumerate(A1):
    lhs = sum(row[j] * x_piv1[j] for j in range(3))
    ok = "OK" if abs(lhs - b1[i]) < 1e-9 else "FAIL"
    print(f"   Уравнение {i+1}: {lhs:.6f} = {b1[i]} -> {ok}")



print("\n\n" + "="*70)
print("ЗАДАЧА 2. Диагональное преобладание и его потеря")
print("="*70)


A_A = [
    [10, 2, 1],
    [1, 8, 2],
    [2, 1, 12]
]
b_A = [13, 11, 15]


A_B = [
    [1, 2, 10],
    [2, 8, 1],
    [12, 1, 2]
]
b_B = [13, 11, 15]

systems = {"A": (A_A, b_A), "B": (A_B, b_B)}
results_table = []

for name, (A_mat, b_vec) in systems.items():
    M = np.array(A_mat, dtype=float)
    diag_dom = True
    for i in range(len(A_mat)):
        diag = abs(A_mat[i][i])
        off_diag_sum = sum(abs(A_mat[i][j]) for j in range(len(A_mat)) if j != i)
        if diag <= off_diag_sum:
            diag_dom = False
            break
    
    det_val = np.linalg.det(M)
    cond_val = np.linalg.cond(M)
    

    try:
        x_no_piv, _ = gauss_solve(A_mat, b_vec, verbose=False, eps=1e-12)
        err_no_piv = np.linalg.norm(np.array(x_no_piv) - np.linalg.solve(M, np.array(b_vec)))
    except Exception:
        x_no_piv = None
        err_no_piv = float('inf')
        

    try:
        x_piv, _ = gauss_solve(A_mat, b_vec, verbose=False, eps=1e-12)
        err_piv = np.linalg.norm(np.array(x_piv) - np.linalg.solve(M, np.array(b_vec)))
    except Exception:
        x_piv = None
        err_piv = float('inf')
        
    results_table.append({
        'Система': name,
        'Диаг. преобл.': 'есть' if diag_dom else 'нет',
        'det A': f"{det_val:.4f}",
        'cond(A)': f"{cond_val:.4f}",
        'Ошибка без piv': f"{err_no_piv:.2e}" if err_no_piv != float('inf') else '—',
        'Ошибка с piv': f"{err_piv:.2e}" if err_piv != float('inf') else '—'
    })

print("\nТаблица характеристик систем:")
print(f"{'Система':<8} | {'Диаг. преобл.':<14} | {'det A':<10} | {'cond(A)':<10} | {'Ошибка без piv':<15} | {'Ошибка с piv':<15}")
print("-" * 80)
for r in results_table:
    print(f"{r['Система']:<8} | {r['Диаг. преобл.']:<14} | {r['det A']:<10} | {r['cond(A)']:<10} | {r['Ошибка без piv']:<15} | {r['Ошибка с piv']:<15}")