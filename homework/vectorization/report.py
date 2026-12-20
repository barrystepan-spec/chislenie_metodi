# vectorization: решения заданий
# студент: Степан

import math
import time
import numpy as np

def measure(fn, x, repeat=3):
    best = float("inf")
    result = ()
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn(x)
        t1 = time.perf_counter()
        best = min(best, t1 - t0)
    return result, best

rng = np.random.default_rng(42)

print("=" * 60)
print("ЗАДАЧА 1. Сумма массива")
print("=" * 60)
print(f"{'Размер (n)':<12} | {'Цикл (мс)':<12} | {'NumPy (мс)':<12} | {'Ускорение':<10}")
print("-" * 60)
for n in [10**5, 10**6, 10**7]:
    a = rng.normal(size=n)
    def loop_sum(arr):
        s = 0.0
        for x in arr: s += x
        return s
    def numpy_sum(arr): return arr.sum()
    r_loop, t_loop = measure(loop_sum, a)
    r_numpy, t_numpy = measure(numpy_sum, a)
    print(f"{n:<12} | {t_loop*1000:<12.1f} | {t_numpy*1000:<12.1f} | {t_loop/t_numpy:<10.1f}x")
print("Вывод: NumPy быстрее в сотни раз благодаря C и SIMD.\n")

print("=" * 60)
print("ЗАДАЧА 2. Среднее и std")
print("=" * 60)
a = rng.normal(size=10**6)
def loop_stats(arr):
    s, sq = 0.0, 0.0
    for x in arr:
        s += x; sq += x*x
    mean = s / len(arr)
    return mean, math.sqrt(sq/len(arr) - mean**2)
def numpy_stats(arr): return arr.mean(), arr.std()
r_loop, t_loop = measure(loop_stats, a)
r_numpy, t_numpy = measure(numpy_stats, a)
print(f"{'Метод':<15} | {'Время (мс)':<12} | {'Mean':<10} | {'Std':<10}")
print("-" * 60)
print(f"{'Цикл':<15} | {t_loop*1000:<12.1f} | {r_loop[0]:<10.4f} | {r_loop[1]:<10.4f}")
print(f"{'NumPy':<15} | {t_numpy*1000:<12.1f} | {r_numpy[0]:<10.4f} | {r_numpy[1]:<10.4f}")
print(f"\nУскорение: {t_loop/t_numpy:.1f}x")
print("Вывод: NumPy быстрее в десятки раз, точность сохраняется.\n")

print("=" * 60)
print("ЗАДАЧА 3. sin(x) + x^2")
print("=" * 60)
a = rng.normal(size=10**6) * 10
def loop_transform(arr): return [math.sin(x) + x*x for x in arr]
def numpy_transform(arr): return np.sin(arr) + arr**2
r_loop, t_loop = measure(loop_transform, a)
r_numpy, t_numpy = measure(numpy_transform, a)
print(f"{'Метод':<15} | {'Время (мс)':<12}")
print("-" * 30)
print(f"{'Цикл':<15} | {t_loop*1000:<12.1f}")
print(f"{'NumPy':<15} | {t_numpy*1000:<12.1f}")
print(f"\nУскорение: {t_loop/t_numpy:.1f}x")
print("Вывод: Векторизация избавляет от вызова math.sin миллион раз.\n")

print("=" * 60)
print("ЗАДАЧА 4. Условная замена (clip)")
print("=" * 60)
a = rng.normal(size=10**6)
def loop_clip(arr):
    res = []
    for x in arr:
        if x < 0: res.append(0)
        elif x > 1: res.append(1)
        else: res.append(x)
    return res
def numpy_clip(arr): return np.clip(arr, 0, 1)
r_loop, t_loop = measure(loop_clip, a)
r_numpy, t_numpy = measure(numpy_clip, a)
print(f"{'Метод':<15} | {'Время (мс)':<12}")
print("-" * 30)
print(f"{'Цикл':<15} | {t_loop*1000:<12.1f}")
print(f"{'NumPy':<15} | {t_numpy*1000:<12.1f}")
print(f"\nУскорение: {t_loop/t_numpy:.1f}x")
print("Вывод: np.clip заменяет громоздкий цикл одной командой.\n")

print("=" * 60)
print("ЗАДАЧА 5. Сумма по строкам матрицы")
print("=" * 60)
m = rng.normal(size=(10**5, 10))
def loop_sum_rows(mat):
    result = [0.0] * mat.shape[0]
    for i in range(mat.shape[0]):
        s = 0.0
        for j in range(mat.shape[1]): s += mat[i, j]
        result[i] = s
    return result
def numpy_sum_rows(mat): return mat.sum(axis=1)
r_loop, t_loop = measure(loop_sum_rows, m)
r_numpy, t_numpy = measure(numpy_sum_rows, m)
print(f"{'Метод':<15} | {'Время (мс)':<12}")
print("-" * 30)
print(f"{'Цикл':<15} | {t_loop*1000:<12.1f}")
print(f"{'NumPy':<15} | {t_numpy*1000:<12.1f}")
print(f"\nУскорение: {t_loop/t_numpy:.1f}x")
print("Вывод: axis=1 заменяет двойной цикл одной строкой.\n")

print("=" * 60)
print("ЗАДАЧА 6. Среднее по столбцам и нормировка")
print("=" * 60)
m = rng.normal(size=(10**5, 10))
def loop_normalize(mat):
    means = [0.0] * mat.shape[1]
    for j in range(mat.shape[1]):
        s = 0.0
        for i in range(mat.shape[0]): s += mat[i, j]
        means[j] = s / mat.shape[0]
    result = np.zeros_like(mat)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            result[i, j] = mat[i, j] - means[j]
    return result
def numpy_normalize(mat): return mat - mat.mean(axis=0)
r_loop, t_loop = measure(loop_normalize, m)
r_numpy, t_numpy = measure(numpy_normalize, m)
print(f"{'Метод':<15} | {'Время (мс)':<12}")
print("-" * 30)
print(f"{'Цикл':<15} | {t_loop*1000:<12.1f}")
print(f"{'NumPy':<15} | {t_numpy*1000:<12.1f}")
print(f"\nУскорение: {t_loop/t_numpy:.1f}x")
print("Вывод: broadcasting (m - m.mean(axis=0)) работает в разы быстрее.\n")

print("=" * 60)
print("ЗАДАЧА 7. Поиск максимума и его индекса")
print("=" * 60)
a = rng.normal(size=10**6)
def loop_argmax(arr):
    max_val, max_idx = arr[0], 0
    for i in range(1, len(arr)):
        if arr[i] > max_val:
            max_val, max_idx = arr[i], i
    return max_val, max_idx
def numpy_argmax(arr): return arr.max(), arr.argmax()
r_loop, t_loop = measure(loop_argmax, a)
r_numpy, t_numpy = measure(numpy_argmax, a)
print(f"{'Метод':<15} | {'Время (мс)':<12}")
print("-" * 30)
print(f"{'Цикл':<15} | {t_loop*1000:<12.1f}")
print(f"{'NumPy':<15} | {t_numpy*1000:<12.1f}")
print(f"\nУскорение: {t_loop/t_numpy:.1f}x")
print("Вывод: Встроенные функции max и argmax работают на уровне C.\n")

print("=" * 60)
print("ЗАДАЧА 8. Фильтрация по порогу")
print("=" * 60)
a = rng.normal(size=10**6)
def loop_filter(arr): return [x for x in arr if x > 0]
def numpy_filter(arr): return arr[arr > 0]
r_loop, t_loop = measure(loop_filter, a)
r_numpy, t_numpy = measure(numpy_filter, a)
print(f"{'Метод':<15} | {'Время (мс)':<12}")
print("-" * 30)
print(f"{'Цикл':<15} | {t_loop*1000:<12.1f}")
print(f"{'NumPy':<15} | {t_numpy*1000:<12.1f}")
print(f"\nУскорение: {t_loop/t_numpy:.1f}x")
print("Вывод: Булева маска работает быстрее и экономнее по памяти.\n")

print("=" * 60)
print("ЗАДАЧА 9. Замена по маске (in-place)")
print("=" * 60)
a = rng.normal(size=10**6)
def loop_abs_inplace(arr):
    for i in range(len(arr)):
        if arr[i] < 0: arr[i] = -arr[i]
    return arr
def numpy_abs_inplace(arr):
    arr[arr < 0] *= -1
    return arr
r_loop, t_loop = measure(loop_abs_inplace, a.copy())
r_numpy, t_numpy = measure(numpy_abs_inplace, a.copy())
print(f"{'Метод':<15} | {'Время (мс)':<12}")
print("-" * 30)
print(f"{'Цикл':<15} | {t_loop*1000:<12.1f}")
print(f"{'NumPy':<15} | {t_numpy*1000:<12.1f}")
print(f"\nУскорение: {t_loop/t_numpy:.1f}x")
print("Вывод: Замена по маске в NumPy выполняется одной командой.\n")

print("=" * 60)
print("ЗАДАЧА 10. Комбинированная маска")
print("=" * 60)
a = rng.normal(size=10**6)
def loop_combo_filter(arr): return [x for x in arr if -1 < x < 1]
def numpy_combo_filter(arr): return arr[(arr > -1) & (arr < 1)]
r_loop, t_loop = measure(loop_combo_filter, a)
r_numpy, t_numpy = measure(numpy_combo_filter, a)
print(f"{'Метод':<15} | {'Время (мс)':<12}")
print("-" * 30)
print(f"{'Цикл':<15} | {t_loop*1000:<12.1f}")
print(f"{'NumPy':<15} | {t_numpy*1000:<12.1f}")
print(f"\nУскорение: {t_loop/t_numpy:.1f}x")
print("Вывод: В NumPy нужно использовать скобки (a > -1) & (a < 1), иначе будет ошибка.\n")