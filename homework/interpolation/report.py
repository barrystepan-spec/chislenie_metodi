# interpolation: решения заданий
# студент: Степан

import numpy as np
import matplotlib.pyplot as plt

def linear_interp(x_nodes, y_nodes, x):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    i = np.clip(np.searchsorted(x_nodes, x) - 1, 0, len(x_nodes) - 2)
    x0, x1 = x_nodes[i], x_nodes[i + 1]
    y0, y1 = y_nodes[i], y_nodes[i + 1]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

def lagrange(x_nodes, y_nodes, x):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    n = len(x_nodes)
    result = np.zeros_like(x)
    for i in range(n):
        basis = np.ones_like(x)
        for j in range(n):
            if j != i:
                basis *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * basis
    return result

print("ЗАДАЧА 1")
xn = np.arange(0.0, 3.01, 0.5)
yn = np.array([1.000, 1.649, 2.718, 4.482, 7.389, 12.182, 20.086])
xt = np.array([0.25, 0.75, 1.25, 1.75, 2.25, 2.75])
y_true = np.exp(xt)
y_lin = linear_interp(xn, yn, xt)
y_lag = lagrange(xn, yn, xt)
e_lin = np.abs(y_lin - y_true)
e_lag = np.abs(y_lag - y_true)

print(f"{'x':>5} | {'e^x':>8} | {'линейная':>9} | {'ош. лин.':>9} | {'Лагранж':>9} | {'ош. Лагр.':>10}")
for i in range(len(xt)):
    print(f"{xt[i]:>5.2f} | {y_true[i]:>8.4f} | {y_lin[i]:>9.4f} | {e_lin[i]:>9.4f} | {y_lag[i]:>9.4f} | {e_lag[i]:>10.6f}")
print(f"\nМаксимальная ошибка: линейная {e_lin.max():.4f}, Лагранж {e_lag.max():.6f}")
print(f"Средняя ошибка: линейная {e_lin.mean():.4f}, Лагранж {e_lag.mean():.6f}")
print(f"Отношение ошибок (лин. / Лагр.): по максимуму {e_lin.max() / e_lag.max():.0f}, по среднему {e_lin.mean() / e_lag.mean():.0f}")
print(f"Проверка с np.interp: max |разность| = {np.max(np.abs(y_lin - np.interp(xt, xn, yn))):.2e}")

h = 0.5
theory = h**2 / 8 * np.exp(xt)
print("\nОшибка линейной интерполяции и оценка h²/8·f″(x):")
print(f"{'x':>5} | {'ошибка':>8} | {'оценка':>8} | {'отношение':>9}")
for i in range(len(xt)):
    print(f"{xt[i]:>5.2f} | {e_lin[i]:>8.4f} | {theory[i]:>8.4f} | {e_lin[i] / theory[i]:>9.3f}")
print(f"Оценка максимума на [0, 3]: h²/8·e³ = {h**2 / 8 * np.exp(3):.4f}")

xx = np.linspace(0, 3, 400)
plt.figure(figsize=(10, 6))
plt.plot(xx, np.exp(xx), 'k-', lw=1.5, label='истина e^x')
plt.plot(xx, linear_interp(xn, yn, xx), 'b--', label='линейная')
plt.plot(xx, lagrange(xn, yn, xx), 'r-.', label='Лагранж')
plt.plot(xn, yn, 'ko', ms=7, label='узлы таблицы')
plt.xlabel('x'); plt.ylabel('y'); plt.title('Задача 1: интерполяция e^x')
plt.legend(); plt.grid(True, alpha=0.3); plt.show()

print("\nЗАДАЧА 2")
f = np.abs
xn = np.linspace(-2, 2, 9)
yn = f(xn)
xt = np.array([-1.75, -0.75, -0.25, 0.25, 0.75, 1.75])
y_true = f(xt)
y_lin = linear_interp(xn, yn, xt)
y_lag = lagrange(xn, yn, xt)
e_lin = np.abs(y_lin - y_true)
e_lag = np.abs(y_lag - y_true)

print("Узлы:", xn)
print(f"{'x':>6} | {'|x|':>6} | {'линейная':>9} | {'ош. лин.':>9} | {'Лагранж':>9} | {'ош. Лагр.':>10}")
for i in range(len(xt)):
    print(f"{xt[i]:>6.2f} | {y_true[i]:>6.3f} | {y_lin[i]:>9.4f} | {e_lin[i]:>9.4f} | {y_lag[i]:>9.4f} | {e_lag[i]:>10.4f}")
print(f"\nМаксимальная ошибка: линейная {e_lin.max():.4f}, Лагранж {e_lag.max():.4f}")

xx = np.linspace(-2, 2, 400)
plt.figure(figsize=(10, 6))
plt.plot(xx, f(xx), 'k-', lw=1.5, label='истина |x|')
plt.plot(xx, linear_interp(xn, yn, xx), 'b--', label='линейная')
plt.plot(xx, lagrange(xn, yn, xx), 'r-.', label='Лагранж')
plt.plot(xn, yn, 'ko', ms=7, label='узлы таблицы')
plt.xlabel('x'); plt.ylabel('y'); plt.title('Задача 2: интерполяция |x|')
plt.legend(); plt.grid(True, alpha=0.3); plt.show()

print("\nЗАДАЧА 3")
hour = np.arange(0.0, 23.0, 2.0)
T = np.array([15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 23.1, 24.0, 23.2, 20.1, 17.5, 15.8])
mask = hour != 12
xn, yn = hour[mask], T[mask]
print(f"Узлов после удаления точки: {len(xn)}")

t_miss = 12.0
v_lin = round(float(linear_interp(xn, yn, t_miss)[0]), 1)
v_lag = round(float(lagrange(xn, yn, t_miss)[0]), 1)
print(f"\n{'Метод':<10} | {'Значение при t=12':>17} | {'Абс. ошибка':>11} | {'Отн. ошибка, %':>14}")
for name, v in (("Линейная", v_lin), ("Лагранж", v_lag)):
    print(f"{name:<10} | {v:>17.1f} | {abs(v - 23.1):>11.1f} | {abs(v - 23.1) / 23.1 * 100:>14.2f}")

t_extra = np.array([3.0, 9.0, 15.0, 21.0])
e_lin5 = np.round(linear_interp(xn, yn, t_extra), 1)
e_lag5 = np.round(lagrange(xn, yn, t_extra), 1)
print("\nВосстановление в точках без эталона:")
print(f"{'t':>4} | {'линейная':>9} | {'Лагранж':>8} | {'разность':>8}")
for i in range(len(t_extra)):
    print(f"{t_extra[i]:>4.0f} | {e_lin5[i]:>9.1f} | {e_lag5[i]:>8.1f} | {abs(e_lin5[i] - e_lag5[i]):>8.1f}")

tt = np.linspace(0, 22, 400)
plt.figure(figsize=(11, 6))
plt.plot(tt, linear_interp(xn, yn, tt), 'b--', label='линейная')
plt.plot(tt, lagrange(xn, yn, tt), 'r-', label='Лагранж')
plt.plot(xn, yn, 'ko', label='узлы (без t = 12)')
plt.plot(t_miss, v_lin, 'bs', ms=9, label=f'линейная при 12: {v_lin}')
plt.plot(t_miss, v_lag, 'r^', ms=9, label=f'Лагранж при 12: {v_lag}')
plt.plot(12, 23.1, 'g*', ms=15, label='настоящая точка (12; 23.1)')
plt.xlabel('час'); plt.ylabel('t, °C'); plt.title('Задача 3: восстановление пропущенной точки')
plt.legend(); plt.grid(True, alpha=0.3); plt.show()