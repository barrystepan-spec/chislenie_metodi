# pr13
import numpy as np
import matplotlib.pyplot as plt


def forward_diff(y, h):
    res = np.full_like(y, np.nan)
    res[:-1] = (y[1:] - y[:-1]) / h
    return res

def backward_diff(y, h):
    res = np.full_like(y, np.nan)
    res[1:] = (y[1:] - y[:-1]) / h
    return res

def central_diff(y, h):
    res = np.full_like(y, np.nan)
    res[1:-1] = (y[2:] - y[:-2]) / (2 * h)
    return res

def second_central(y, h):
    res = np.full_like(y, np.nan)
    res[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / h**2
    return res

print("ЗАДАЧА 1")
names = ["Правая", "Левая", "Центральная"]
theory = ["O(h)", "O(h)", "O(h²)"]

def errors(h):
    x = np.arange(0, 2 * np.pi + 1e-9, h)
    f = np.sin(x)
    d_true = np.cos(x)
    inner = slice(1, -1)
    return [np.abs(d(f, h)[inner] - d_true[inner]).mean()
            for d in (forward_diff, backward_diff, central_diff)]

h = 0.2
e1 = errors(h)
print(f"Пункт 3: h = {h}")
print(f"{'Схема':<12} | {'Средняя абс. ошибка':>20} | Порядок (теория)")
for n, e, o in zip(names, e1, theory):
    print(f"{n:<12} | {e:>20.6f} | {o}")

e2 = errors(h / 2)
print(f"\nПункт 4: h = {h/2}")
for n, a, b in zip(names, e1, e2):
    print(f"{n:<12} | ошибка {b:.6f} | уменьшилась в {a/b:.2f} раз")
print("Теория: O(h) -> в 2 раза, O(h²) -> в 4 раза")

hs = np.array([0.4, 0.2, 0.1, 0.05, 0.025])
errs = np.array([errors(hh) for hh in hs])
print("\nПункт 5: наклоны в log-log")
for k, n in enumerate(names):
    slope = np.polyfit(np.log(hs), np.log(errs[:, k]), 1)[0]
    print(f"{n:<12} | наклон = {slope:.3f}")

plt.figure(figsize=(7, 5))
for k, n in enumerate(names):
    plt.loglog(hs, errs[:, k], 'o-', label=n)
plt.loglog(hs, hs, 'k--', lw=0.8, label='наклон 1')
plt.loglog(hs, hs**2, 'k:', lw=0.8, label='наклон 2')
plt.xlabel('h'); plt.ylabel('средняя абс. ошибка')
plt.title('Задача 1: ошибка vs h'); plt.legend(); plt.grid(True, which='both', alpha=0.3)
plt.show()

print("\nЗАДАЧА 2")
t = np.arange(0.0, 4.01, 0.25)
h = t[1] - t[0]
s = 2 * t**2 + 3 * t + 1
v_true = 4 * t + 3
a_true = np.full_like(t, 4.0)
inner = slice(1, -1)

v_fwd, v_bwd, v_cen = forward_diff(s, h), backward_diff(s, h), central_diff(s, h)
a_cen = second_central(s, h)

print("Ошибки скорости без шума (внутр. точки):")
for n, v in zip(names, (v_fwd, v_bwd, v_cen)):
    print(f"{n:<12} | {np.abs(v[inner] - v_true[inner]).mean():.4f}")

rng = np.random.default_rng(42)
s_noisy = s + rng.normal(0, 0.05, size=len(s))
v_noisy, a_noisy = central_diff(s_noisy, h), second_central(s_noisy, h)

s_ma = s_noisy.copy()
s_ma[1:-1] = (s_noisy[:-2] + s_noisy[1:-1] + s_noisy[2:]) / 3
v_ma, a_ma = central_diff(s_ma, h), second_central(s_ma, h)

def err(x, true):
    m = ~np.isnan(x)
    m[0] = m[-1] = False
    return np.abs(x[m] - true[m]).mean()

print("\nТаблица ошибок:")
print(f"{'Величина':<30} | {'без шума':>10} | {'σ=0.05':>10}")
print(f"{'Скорость (центр. разность)':<30} | {err(v_cen, v_true):>10.4f} | {err(v_noisy, v_true):>10.4f}")
print(f"{'Ускорение (вторая разность)':<30} | {err(a_cen, a_true):>10.4f} | {err(a_noisy, a_true):>10.4f}")

print("\nПосле сглаживания (шумные данные):")
print(f"{'Метод':<25} | {'ошибка v':>9} | {'ошибка a':>9}")
print(f"{'без сглаживания':<25} | {err(v_noisy, v_true):>9.4f} | {err(a_noisy, a_true):>9.4f}")
print(f"{'скользящее среднее (3)':<25} | {err(v_ma, v_true):>9.4f} | {err(a_ma, a_true):>9.4f}")

fig, axes = plt.subplots(3, 1, figsize=(10, 12))
axes[0].plot(t, s, 'k-', lw=2, label='чистое')
axes[0].plot(t, s_noisy, 'ro', ms=5, label='шумное')
axes[0].set_ylabel('s(t)'); axes[0].set_title('Положение'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(t, v_true, 'k--', label='истина')
axes[1].plot(t, v_cen, 'g^', label='без шума')
axes[1].plot(t, v_noisy, 'ro', label='с шумом')
axes[1].plot(t, v_ma, 'bs', ms=4, label='после сглаживания')
axes[1].set_ylabel('v(t)'); axes[1].set_title('Скорость'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
axes[2].plot(t, a_true, 'k--', label='истина')
axes[2].plot(t, a_cen, 'g^', label='без шума')
axes[2].plot(t, a_noisy, 'ro', label='с шумом')
axes[2].plot(t, a_ma, 'bs', ms=4, label='после сглаживания')
axes[2].set_xlabel('t'); axes[2].set_ylabel('a(t)'); axes[2].set_title('Ускорение')
axes[2].legend(); axes[2].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()

print("\nЗАДАЧА 3")
hour = np.arange(0, 24, 2).astype(float)
T = np.array([15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 23.1, 24.0, 23.2, 20.1, 17.5, 15.8])
h = 2.0

print("Час | T, °C")
for x, y in zip(hour, T):
    print(f"{x:>3.0f} | {y:>5.1f}")

d_fwd, d_bwd, d_cen = forward_diff(T, h), backward_diff(T, h), central_diff(T, h)
a_T = second_central(T, h)

plt.figure(figsize=(10, 5))
plt.plot(hour, d_fwd, 'g^-', label='правая')
plt.plot(hour, d_bwd, 'bv-', label='левая')
plt.plot(hour, d_cen, 'ro-', label='центральная')
plt.axhline(0, color='k', lw=0.5)
plt.xlabel('час'); plt.ylabel('dT/dt, °C/ч'); plt.title('Скорость изменения температуры')
plt.legend(); plt.grid(True, alpha=0.3); plt.show()

i_up, i_down = np.nanargmax(d_cen), np.nanargmin(d_cen)
print(f"\nБыстрее всего растёт: час {hour[i_up]:.0f}, {d_cen[i_up]:.2f} °C/ч")
print(f"Быстрее всего падает: час {hour[i_down]:.0f}, {d_cen[i_down]:.2f} °C/ч")
print(f"Максимум T: час {hour[np.argmax(T)]:.0f}, {T.max()} °C")
print(f"Скорость переходит через 0 между часами: "
      + ", ".join(f"{hour[i]:.0f}–{hour[i+1]:.0f}" for i in range(1, len(T) - 2)
                  if d_cen[i] * d_cen[i + 1] < 0))

print("\nУскорение (вторая разность):")
for x, a in zip(hour[1:-1], a_T[1:-1]):
    print(f"час {x:>2.0f}: {a:>6.3f} °C/ч²")
print("Смена знака ускорения между часами: "
      + ", ".join(f"{hour[i]:.0f}–{hour[i+1]:.0f}" for i in range(1, len(T) - 2)
                  if a_T[i] * a_T[i + 1] < 0))

plt.figure(figsize=(10, 5))
plt.plot(hour[1:-1], a_T[1:-1], 'mo-')
plt.axhline(0, color='k', lw=0.5)
plt.xlabel('час'); plt.ylabel('d²T/dt², °C/ч²'); plt.title('Ускорение изменения температуры')
plt.grid(True, alpha=0.3); plt.show()

sigma = 0.5
print(f"\nσ = {sigma} °C:")
print(f"Погрешность скорости   σ/(√2·h)  = {sigma/(np.sqrt(2)*h):.3f} °C/ч")
print(f"Погрешность ускорения  σ·√6/h²   = {sigma*np.sqrt(6)/h**2:.3f} °C/ч²")
print(f"Разброс a (std)        = {np.nanstd(a_T):.3f} °C/ч²")
print(f"Разброс a: max-min     = {np.nanmax(a_T)-np.nanmin(a_T):.3f} °C/ч²")