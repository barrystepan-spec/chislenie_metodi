# pr14
import numpy as np
import matplotlib.pyplot as plt

def rect_left(y, h):
    return h * np.sum(y[:-1])

def rect_right(y, h):
    return h * np.sum(y[1:])

def rect_middle(y, h):
    return h * np.sum(0.5 * (y[:-1] + y[1:]))

def trapezoid(y, h):
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])

print("ЗАДАЧА 1")
funcs = [("x", lambda x: x, 2.0),
         ("x^2", lambda x: x**2, 8 / 3),
         ("e^x", np.exp, np.exp(2) - 1)]
cols = ["левые", "правые", "средние", "трапеции"]

def all_errors(f, exact, h):
    x = np.arange(0.0, 2.0 + h / 2, h)
    y = f(x)
    return [abs(rect_left(y, h) - exact),
            abs(rect_right(y, h) - exact),
            abs(rect_middle(y, h) - exact),
            abs(trapezoid(y, h) - exact)]

res = {}
for h_test in (0.1, 0.05):
    print(f"\nОшибки при h = {h_test}")
    print(f"{'Функция':<8} | " + " | ".join(f"{c:>10}" for c in cols))
    for name, f, exact in funcs:
        e = all_errors(f, exact, h_test)
        res[(name, h_test)] = e
        print(f"{name:<8} | " + " | ".join(f"{v:>10.6f}" for v in e))

print("\nВо сколько раз уменьшилась ошибка (h: 0.1 -> 0.05)")
print(f"{'Функция':<8} | " + " | ".join(f"{c:>10}" for c in cols))
for name, f, exact in funcs:
    e1, e2 = res[(name, 0.1)], res[(name, 0.05)]
    row = [f"{a/b:>10.2f}" if a > 1e-12 and b > 1e-12 else f"{'—':>10}"
           for a, b in zip(e1, e2)]
    print(f"{name:<8} | " + " | ".join(row))

print("\nЗАДАЧА 2")
t = np.arange(0.0, 10.01, 0.5)
h = t[1] - t[0]
n = len(t) - 1
v_clean = 3 + 2 * np.sin(np.pi * t / 5)
S_true = 30.0

rng = np.random.default_rng(7)
z = rng.normal(0, 1, len(t))
v_noisy = v_clean + 0.2 * z
v_noisy1 = v_clean + 1.0 * z

print("t:", t)
print("v (σ=0.2):", np.round(v_noisy, 3))

S0 = trapezoid(v_clean, h)
S02 = trapezoid(v_noisy, h)
S1 = trapezoid(v_noisy1, h)
print(f"\nИстинный путь: {S_true:.4f}")
print(f"{'Случай':<18} | {'S (трапеции)':>12} | {'Абс. ошибка':>11}")
print(f"{'Без шума':<18} | {S0:>12.4f} | {abs(S0 - S_true):>11.4f}")
print(f"{'С шумом σ = 0.2':<18} | {S02:>12.4f} | {abs(S02 - S_true):>11.4f}")
print(f"{'С шумом σ = 1.0':<18} | {S1:>12.4f} | {abs(S1 - S_true):>11.4f}")
print(f"\nТеор. ошибка σ·√n·h: σ=0.2 -> {0.2*np.sqrt(n)*h:.4f}, σ=1.0 -> {1.0*np.sqrt(n)*h:.4f}")

def moving_average3(y):
    r = y.copy()
    r[1:-1] = (y[:-2] + y[1:-1] + y[2:]) / 3
    return r

v_smooth = moving_average3(v_noisy)
v_smooth1 = moving_average3(v_noisy1)
S_sm = trapezoid(v_smooth, h)
S_sm1 = trapezoid(v_smooth1, h)
print("\nПосле скользящего среднего (окно 3):")
print(f"σ = 0.2: S = {S_sm:.4f}, ошибка = {abs(S_sm - S_true):.4f} (было {abs(S02 - S_true):.4f})")
print(f"σ = 1.0: S = {S_sm1:.4f}, ошибка = {abs(S_sm1 - S_true):.4f} (было {abs(S1 - S_true):.4f})")

t_fine = np.linspace(0, 10, 300)
v_fine = 3 + 2 * np.sin(np.pi * t_fine / 5)
plt.figure(figsize=(10, 5))
plt.plot(t_fine, v_fine, 'k-', lw=1.5, label='истина')
plt.plot(t, v_noisy, 'ro-', ms=4, lw=0.8, label='шумная (σ = 0.2)')
plt.plot(t, v_smooth, 'bs-', ms=4, lw=0.8, label='сглаженная')
plt.xlabel('t, с'); plt.ylabel('v(t), м/с'); plt.title('Скорость')
plt.legend(); plt.grid(True, alpha=0.3); plt.show()

print("\nЗАДАЧА 3")
hour = np.arange(0.0, 24.01, 2.0)
P = np.array([2.0, 1.8, 1.6, 1.7, 2.4, 3.5, 4.6, 4.9, 4.4, 3.8, 3.1, 2.5, 2.1])
h = 2.0

print("Час | P, кВт")
for x, y in zip(hour, P):
    print(f"{x:>3.0f} | {y:>5.1f}")

E_trap = trapezoid(P, h)
E_left = rect_left(P, h)
E_right = rect_right(P, h)
inner = np.sum(P[1:-1])
print(f"\nТрапеции: E = {h}·({P[0]}/2 + {inner:.1f} + {P[-1]}/2) = {E_trap:.2f} кВт·ч")
print(f"Левые прямоугольники:  {E_left:.2f} кВт·ч")
print(f"Правые прямоугольники: {E_right:.2f} кВт·ч")
print(f"Интервал: [{min(E_left, E_right):.2f}, {max(E_left, E_right):.2f}] кВт·ч")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, mode, title, color in [
    (axes[0], 'left', f'Левые прямоугольники, E = {E_left:.2f}', 'steelblue'),
    (axes[1], 'right', f'Правые прямоугольники, E = {E_right:.2f}', 'coral')
]:
    ax.plot(hour, P, 'k-', lw=1)
    for i in range(len(hour) - 1):
        val = P[i] if mode == 'left' else P[i+1]
        ax.fill_between([hour[i], hour[i+1]], 0, [val, val], color=color, alpha=0.4, edgecolor='k')
    ax.set_title(title); ax.set_xlabel('час'); ax.set_ylabel('P, кВт'); ax.grid(True, alpha=0.3)

axes[2].plot(hour, P, 'k-', lw=1)
for i in range(len(hour) - 1):
    axes[2].fill_between([hour[i], hour[i+1]], [0, 0], [P[i], P[i+1]],
                         color='seagreen', alpha=0.4, edgecolor='k')
axes[2].set_title(f'Трапеции, E = {E_trap:.2f}')
axes[2].set_xlabel('час'); axes[2].set_ylabel('P, кВт'); axes[2].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()

dP = np.diff(P) / h
up = [f"{hour[i]:.0f}–{hour[i+1]:.0f}" for i in np.where(np.isclose(dP, dP.max()))[0]]
down = [f"{hour[i]:.0f}–{hour[i+1]:.0f}" for i in np.where(np.isclose(dP, dP.min()))[0]]
print(f"\nБыстрее всего растёт: часы {', '.join(up)}, {dP.max():.2f} кВт/ч")
print(f"Быстрее всего падает: часы {', '.join(down)}, {dP.min():.2f} кВт/ч")
print(f"Максимум мощности: час {hour[np.argmax(P)]:.0f}, {P.max()} кВт")