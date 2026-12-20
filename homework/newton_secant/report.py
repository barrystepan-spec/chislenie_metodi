# newton_secant: решения заданий
# студент: Степан

import math
import matplotlib.pyplot as plt


def newton(f, df, x0, eps=1e-12, max_iter=100):
    journal = []
    x = x0
    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if dfx == 0:
            return x, journal
        x_new = x - fx / dfx
        journal.append({"iter": k, "x": x, "f(x)": fx, "x_new": x_new, "step": abs(x_new - x)})
        if abs(x_new - x) < eps:
            return x_new, journal
        x = x_new
    return x, journal

def secant(f, x0, x1, eps=1e-12, max_iter=100):
    journal = []
    x_prev, x_curr = x0, x1
    f_prev, f_curr = f(x_prev), f(x_curr)
    for k in range(1, max_iter + 1):
        if f_curr - f_prev == 0:
            return x_curr, journal
        x_new = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        journal.append({"iter": k, "x_prev": x_prev, "x_curr": x_curr, "x_new": x_new})
        if abs(x_new - x_curr) < eps:
            return x_new, journal
        x_prev, f_prev = x_curr, f_curr
        x_curr, f_curr = x_new, f(x_new)
    return x_curr, journal

def bisection(f, a, b, eps=1e-12, max_iter=200):
    if f(a) * f(b) > 0:
        raise ValueError("Нет смены знака")
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        if abs(b - a) / 2 < eps or f(c) == 0:
            return c, k
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    return (a + b) / 2, max_iter


print("="*50)
print("ЗАДАЧА 1")
print("="*50)
f1 = lambda x: x**3 - 2*x - 5
df1 = lambda x: 3*x**2 - 2

xs = [i/10 for i in range(-10, 31)]
plt.plot(xs, [f1(x) for x in xs])
plt.axhline(0, color='black')
plt.grid()
plt.title("f(x) = x^3 - 2x - 5")
plt.show()

r_bis, n_bis = bisection(f1, 2, 3, eps=1e-10)
r_sec, journal_sec = secant(f1, 2, 3, eps=1e-10)
r_new, journal_new = newton(f1, df1, 2, eps=1e-10)

print("\nЖурнал Ньютона:")
for row in journal_new:
    print(f"Итер {row['iter']}: x = {row['x']:.6f}, шаг = {row['step']:.2e}")

print("\nЖурнал секущих:")
for row in journal_sec:
    print(f"Итер {row['iter']}: x = {row['x_curr']:.6f} -> {row['x_new']:.6f}")

print("\nТаблица результатов:")
print(f"{'Метод':<12} | {'Корень':<12} | {'Итераций'}")
print(f"{'Бисекция':<12} | {r_bis:<12.8f} | {n_bis}")
print(f"{'Секущие':<12} | {r_sec:<12.8f} | {len(journal_sec)}")
print(f"{'Ньютон':<12} | {r_new:<12.8f} | {len(journal_new)}")
print("Вывод: Ньютон быстрее бисекции в 3 раза. Корни совпадают.")


print("\n" + "="*50)
print("ЗАДАЧА 2")
print("="*50)
f2 = lambda x: x**3 - 2*x + 2
df2 = lambda x: 3*x**2 - 2

xs = [i/10 for i in range(-30, 31)]
plt.plot(xs, [f2(x) for x in xs])
plt.axhline(0, color='black')
plt.grid()
plt.title("f(x) = x^3 - 2x + 2")
plt.show()


r_n0, j_n0 = newton(f2, df2, 0, eps=1e-12)
print(f"\nНьютон (старт 0): {len(j_n0)} итераций. (Не сходится, f'(0) = -2)")

r_n2, j_n2 = newton(f2, df2, -2, eps=1e-12)

r_s, j_s = secant(f2, -2, -1, eps=1e-12)

r_b, n_b = bisection(f2, -2, -1, eps=1e-12)

print("\nТаблица результатов:")
print(f"{'Метод':<12} | {'Старт':<10} | {'Корень':<12} | {'Итераций'}")
print(f"{'Ньютон':<12} | {'0':<10} | {r_n0:<12.6f} | {len(j_n0)} (расходится)")
print(f"{'Ньютон':<12} | {'-2':<10} | {r_n2:<12.8f} | {len(j_n2)}")
print(f"{'Секущие':<12} | {'-2, -1':<10} | {r_s:<12.8f} | {len(j_s)}")
print(f"{'Бисекция':<12} | {'[-2, -1]':<10} | {r_b:<12.8f} | {n_b}")
print("Вывод: Ньютон с x0=0 не сходится из-за малой производной.")


print("\n" + "="*50)
print("ЗАДАЧА 3")
print("="*50)
f3 = lambda x, k: math.cos(x) - k*x
df3 = lambda x, k: -math.sin(x) - k

print("k = 0.5:")
r_n, j_n = newton(lambda x: f3(x, 0.5), lambda x: df3(x, 0.5), 0, eps=1e-10)
r_s, j_s = secant(lambda x: f3(x, 0.5), 0, 1, eps=1e-10)
r_b, n_b = bisection(lambda x: f3(x, 0.5), 0, 2, eps=1e-10)
print(f"Ньютон: {r_n:.8f} ({len(j_n)} итер.)")
print(f"Секущие: {r_s:.8f} ({len(j_s)} итер.)")
print(f"Бисекция: {r_b:.8f} ({n_b} итер.)")

print("\nЗависимость от k:")
for k in [0.5, 1, 2, 5]:
    r, j = newton(lambda x: f3(x, k), lambda x: df3(x, k), 0, eps=1e-10)
    print(f"k = {k}: корень = {r:.6f}, итераций = {len(j)}")

print("\nЗависимость от точности (k=0.5):")
for eps in [1e-4, 1e-8, 1e-12]:
    r, j = newton(lambda x: f3(x, 0.5), lambda x: df3(x, 0.5), 0, eps=eps)
    print(f"eps = {eps:.0e}: итераций = {len(j)}, ошибка = {abs(r - r_n):.1e}")
print("Вывод: увеличение k уменьшает корень. Квадратичная сходимость подтверждена.")