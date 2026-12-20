# least_squares_fit: решения заданий
# студент: Степан

import numpy as np
import matplotlib.pyplot as plt

def least_squares_linear(x, y):
    n = len(x)
    sx, sy = np.sum(x), np.sum(y)
    sxx, sxy = np.sum(x * x), np.sum(x * y)
    a = (n * sxy - sx * sy) / (n * sxx - sx**2)
    b = (sy - a * sx) / n
    return a, b

def weighted_least_squares_linear(x, y, w):
    sw, swx, swy = np.sum(w), np.sum(w * x), np.sum(w * y)
    swxx, swxy = np.sum(w * x * x), np.sum(w * x * y)
    a = (sw * swxy - swx * swy) / (sw * swxx - swx**2)
    b = (swy - a * swx) / sw
    return a, b

def r2_score(y, y_hat):
    return 1 - np.sum((y - y_hat) ** 2) / np.sum((y - np.mean(y)) ** 2)

def rmse(y, y_hat):
    return np.sqrt(np.mean((y - y_hat) ** 2))

print("ЗАДАЧА 1")
rng = np.random.default_rng(3)
x = np.linspace(0, 10, 25)
sigma = np.concatenate([np.full(10, 2.0), np.full(15, 0.5)])
noise = np.concatenate([rng.normal(0, 2.0, 10), rng.normal(0, 0.5, 15)])
y = 4.0 * x - 1.0 + noise
w = 1 / sigma**2

a_ols, b_ols = least_squares_linear(x, y)
a_wls, b_wls = weighted_least_squares_linear(x, y, w)
a_np, b_np = np.polyfit(x, y, 1)
print(f"np.polyfit (проверка): a = {a_np:.4f}, b = {b_np:.4f}")

y_ols = a_ols * x + b_ols
y_wls = a_wls * x + b_wls
print(f"\n{'Метод':<18} | {'a':>8} | {'b':>8} | {'R²':>8} | {'RMSE':>8}")
print(f"{'Обычный МНК':<18} | {a_ols:>8.4f} | {b_ols:>8.4f} | {r2_score(y, y_ols):>8.4f} | {rmse(y, y_ols):>8.4f}")
print(f"{'Взвешенный МНК':<18} | {a_wls:>8.4f} | {b_wls:>8.4f} | {r2_score(y, y_wls):>8.4f} | {rmse(y, y_wls):>8.4f}")
print(f"{'Истина':<18} | {4.0:>8.4f} | {-1.0:>8.4f} | {'—':>8} | {'—':>8}")

res_ols, res_wls = y - y_ols, y - y_wls
print("\nСтандартное отклонение остатков:")
print(f"{'':<18} | {'точки 1–10':>10} | {'точки 11–25':>11}")
print(f"{'Обычный МНК':<18} | {res_ols[:10].std():>10.4f} | {res_ols[10:].std():>11.4f}")
print(f"{'Взвешенный МНК':<18} | {res_wls[:10].std():>10.4f} | {res_wls[10:].std():>11.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(x[:10], y[:10], 'ro', label='σ = 2.0 (первые 10)')
axes[0].plot(x[10:], y[10:], 'bs', label='σ = 0.5 (остальные 15)')
axes[0].plot(x, y_ols, 'g-', label='обычный МНК')
axes[0].plot(x, y_wls, 'm-', label='взвешенный МНК')
axes[0].plot(x, 4.0 * x - 1.0, 'k--', label='истина')
axes[0].set_xlabel('x'); axes[0].set_ylabel('y'); axes[0].set_title('Модели')
axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(x[:10], res_ols[:10], 'go', label='обычный МНК, σ = 2.0')
axes[1].plot(x[10:], res_ols[10:], 'g^', label='обычный МНК, σ = 0.5')
axes[1].plot(x[:10], res_wls[:10], 'mo', mfc='none', label='взвешенный МНК, σ = 2.0')
axes[1].plot(x[10:], res_wls[10:], 'm^', mfc='none', label='взвешенный МНК, σ = 0.5')
axes[1].axhline(0, color='k', lw=0.8)
axes[1].set_xlabel('x'); axes[1].set_ylabel('остаток'); axes[1].set_title('Остатки')
axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()

print("\nЗАДАЧА 2")
rng = np.random.default_rng(4)
x = np.linspace(0, 3, 50)
y_true = x**3 - 2 * x**2 + x + 5
y = y_true + rng.normal(0, 0.5, 50)

print(f"{'Степень':>7} | {'R²':>8} | {'RMSE':>8} | Совпадает с истиной?")
coefs = {}
for deg in range(1, 6):
    c = np.polyfit(x, y, deg)
    coefs[deg] = c
    y_hat = np.polyval(c, x)
    mark = "x³ − 2x² + x + 5" if deg == 3 else "—"
    print(f"{deg:>7} | {r2_score(y, y_hat):>8.4f} | {rmse(y, y_hat):>8.4f} | {mark}")

print("\nКоэффициенты (от старшей степени к младшей):")
print(f"{'истина':>7} | " + np.array2string(np.array([1, -2, 1, 5]), precision=4))
for deg in range(1, 6):
    print(f"{deg:>7} | " + np.array2string(coefs[deg], precision=4, suppress_small=True))

x_new = 5.0
print(f"\nПрогноз при x = {x_new}: истина = {x_new**3 - 2 * x_new**2 + x_new + 5:.2f}")
for deg in (1, 3, 5):
    print(f"степень {deg}: {np.polyval(coefs[deg], x_new):.2f}")

colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
plt.figure(figsize=(10, 6))
plt.plot(x, y, 'ko', ms=4, label='данные')
xx = np.linspace(0, 3, 300)
for deg in range(1, 6):
    plt.plot(xx, np.polyval(coefs[deg], xx), color=colors[deg - 1], label=f'степень {deg}')
plt.xlabel('x'); plt.ylabel('y'); plt.title('Полиномиальная аппроксимация')
plt.legend(); plt.grid(True, alpha=0.3); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, deg in zip(axes, (1, 3, 5)):
    ax.plot(x, y - np.polyval(coefs[deg], x), 'o-', ms=4, lw=0.8)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_title(f'Остатки, степень {deg}')
    ax.set_xlabel('x'); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()

print("\nЗАДАЧА 3")
rng = np.random.default_rng(5)
n = 100
x1 = rng.uniform(0, 10, n)
x2 = rng.uniform(0, 10, n)
y = 4.0 + 2.0 * x1 + 3.0 * x2 + rng.normal(0, 1.0, n)

X = np.column_stack([np.ones(n), x1, x2])
beta = np.linalg.solve(X.T @ X, X.T @ y)
beta_np = np.linalg.lstsq(X, y, rcond=None)[0]
beta_true = np.array([4.0, 2.0, 3.0])

print(f"{'Коэфф.':<7} | {'МНК':>8} | {'NumPy':>8} | {'Истина':>7} | {'Ошибка':>8}")
for i in range(3):
    print(f"β{i:<6} | {beta[i]:>8.4f} | {beta_np[i]:>8.4f} | {beta_true[i]:>7.1f} | {abs(beta[i] - beta_true[i]):>8.4f}")

y_hat = X @ beta
print(f"\nR² = {r2_score(y, y_hat):.4f}, RMSE = {rmse(y, y_hat):.4f}")

X0 = np.column_stack([x1, x2])
beta0 = np.linalg.lstsq(X0, y, rcond=None)[0]
y_hat0 = X0 @ beta0
print(f"Без столбца единиц: β₁ = {beta0[0]:.4f}, β₂ = {beta0[1]:.4f}, "
      f"R² = {r2_score(y, y_hat0):.4f}, RMSE = {rmse(y, y_hat0):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(y_hat, y, 'bo', ms=4)
lim = [min(y.min(), y_hat.min()), max(y.max(), y_hat.max())]
axes[0].plot(lim, lim, 'r--', label='y = ŷ')
axes[0].set_xlabel('прогноз ŷ'); axes[0].set_ylabel('наблюдение y')
axes[0].set_title('Прогноз и наблюдение'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(y_hat, y - y_hat, 'bo', ms=4)
axes[1].axhline(0, color='k', lw=0.8)
axes[1].set_xlabel('прогноз ŷ'); axes[1].set_ylabel('остаток')
axes[1].set_title('Остатки'); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()