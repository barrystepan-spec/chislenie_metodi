# pr12
import numpy as np
import matplotlib.pyplot as plt

def least_squares_linear(x, y):
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xx = np.sum(x * x)
    sum_xy = np.sum(x * y)
    a = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)
    b = (sum_y - a * sum_x) / n
    return a, b

print("=" * 50)
print("ЗАДАЧА 1")
print("=" * 50)

rng = np.random.default_rng(0)
n = 30
x = rng.uniform(0, 10, n)
y_true = 3 * x + 2
y = y_true + rng.normal(0, 1.5, n)

y_outlier = y.copy()
y_outlier[14] += 20

a_out, b_out = least_squares_linear(x, y_outlier)
y_pred_out = a_out * x + b_out
res_out = y_outlier - y_pred_out
r2_out = 1 - np.sum(res_out**2) / np.sum((y_outlier - y_outlier.mean())**2)
rmse_out = np.sqrt(np.sum(res_out**2) / n)

mask = np.ones(n, dtype=bool)
mask[14] = False
a_clean, b_clean = least_squares_linear(x[mask], y[mask])
y_pred_clean = a_clean * x[mask] + b_clean
res_clean = y[mask] - y_pred_clean
r2_clean = 1 - np.sum(res_clean**2) / np.sum((y[mask] - y[mask].mean())**2)
rmse_clean = np.sqrt(np.sum(res_clean**2) / (n - 1))

print(f"{'Случай':<15} | {'a':<8} | {'b':<8} | {'R2':<8} | {'RMSE':<8}")
print("-" * 55)
print(f"{'С выбросом':<15} | {a_out:<8.2f} | {b_out:<8.2f} | {r2_out:<8.4f} | {rmse_out:<8.2f}")
print(f"{'Без выброса':<15} | {a_clean:<8.2f} | {b_clean:<8.2f} | {r2_clean:<8.4f} | {rmse_clean:<8.2f}")
print(f"{'Истина':<15} | {3.0:<8.2f} | {2.0:<8.2f} | {'-':<8} | {'1.5':<8}")

fig1, axes1 = plt.subplots(2, 2, figsize=(12, 10))
fig1.suptitle("Задача 1: Линейная аппроксимация с выбросом", fontsize=16)

axes1[0, 0].scatter(x, y_outlier, color='red', alpha=0.7)
axes1[0, 0].plot(x, a_out*x + b_out, 'r-', label='МНК')
axes1[0, 0].plot(x, 3*x + 2, 'k--', label='Истина')
axes1[0, 0].set_title("Прямая с выбросом")
axes1[0, 0].legend()
axes1[0, 0].grid(True)

axes1[0, 1].scatter(y_pred_out, res_out, color='red', alpha=0.7)
axes1[0, 1].axhline(0, color='black', linestyle='--')
axes1[0, 1].set_title("Остатки (с выбросом)")
axes1[0, 1].grid(True)

axes1[1, 0].scatter(x[mask], y[mask], color='blue', alpha=0.7)
axes1[1, 0].plot(x[mask], a_clean*x[mask] + b_clean, 'b-', label='МНК')
axes1[1, 0].plot(x[mask], 3*x[mask] + 2, 'k--', label='Истина')
axes1[1, 0].set_title("Прямая без выброса")
axes1[1, 0].legend()
axes1[1, 0].grid(True)

axes1[1, 1].scatter(y_pred_clean, res_clean, color='blue', alpha=0.7)
axes1[1, 1].axhline(0, color='black', linestyle='--')
axes1[1, 1].set_title("Остатки (без выброса)")
axes1[1, 1].grid(True)

plt.tight_layout()
plt.subplots_adjust(top=0.92)
plt.show()


print("\n" + "=" * 50)
print("ЗАДАЧА 2")
print("=" * 50)

rng = np.random.default_rng(1)
n2 = 40
x2 = rng.uniform(-5, 5, n2)
y2_true = 0.5 * x2**2 + x2 + 3
y2 = y2_true + rng.normal(0, 1, n2)

coef1 = np.polyfit(x2, y2, deg=1)
yp1 = np.polyval(coef1, x2)
res1 = y2 - yp1
r2_1 = 1 - np.sum(res1**2) / np.sum((y2 - y2.mean())**2)
rmse_1 = np.sqrt(np.sum(res1**2) / n2)

coef2 = np.polyfit(x2, y2, deg=2)
yp2 = np.polyval(coef2, x2)
res2 = y2 - yp2
r2_2 = 1 - np.sum(res2**2) / np.sum((y2 - y2.mean())**2)
rmse_2 = np.sqrt(np.sum(res2**2) / n2)

coef3 = np.polyfit(x2, y2, deg=3)
yp3 = np.polyval(coef3, x2)
res3 = y2 - yp3
r2_3 = 1 - np.sum(res3**2) / np.sum((y2 - y2.mean())**2)
rmse_3 = np.sqrt(np.sum(res3**2) / n2)

print(f"{'Модель':<15} | {'R2':<8} | {'RMSE':<8} | {'Коэффициенты'}")
print("-" * 70)
print(f"{'Линейная':<15} | {r2_1:<8.4f} | {rmse_1:<8.4f} | -")
print(f"{'Квадратичная':<15} | {r2_2:<8.4f} | {rmse_2:<8.4f} | {np.round(coef2, 2)}")
print(f"{'Кубическая':<15} | {r2_3:<8.4f} | {rmse_3:<8.4f} | -")
print(f"{'Истина':<15} | {'-':<8} | {'1.0':<8} | [0.5, 1.0, 3.0]")

fig2, axes2 = plt.subplots(2, 2, figsize=(12, 10))
fig2.suptitle("Задача 2: Выбор модели", fontsize=16)

x_dense = np.linspace(-5, 5, 100)
axes2[0, 0].scatter(x2, y2, color='gray', alpha=0.5, label='Данные')
axes2[0, 0].plot(x_dense, np.polyval(coef1, x_dense), 'b-', label='Линейная')
axes2[0, 0].plot(x_dense, np.polyval(coef2, x_dense), 'g-', label='Квадратичная')
axes2[0, 0].plot(x_dense, np.polyval(coef3, x_dense), 'r--', label='Кубическая')
axes2[0, 0].set_title("Сравнение моделей")
axes2[0, 0].legend()
axes2[0, 0].grid(True)

axes2[0, 1].scatter(yp1, res1, color='blue', alpha=0.7)
axes2[0, 1].axhline(0, color='black', linestyle='--')
axes2[0, 1].set_title("Остатки линейной модели")
axes2[0, 1].grid(True)

axes2[1, 0].scatter(yp2, res2, color='green', alpha=0.7)
axes2[1, 0].axhline(0, color='black', linestyle='--')
axes2[1, 0].set_title("Остатки квадратичной модели")
axes2[1, 0].grid(True)

axes2[1, 1].scatter(yp3, res3, color='red', alpha=0.7)
axes2[1, 1].axhline(0, color='black', linestyle='--')
axes2[1, 1].set_title("Остатки кубической модели")
axes2[1, 1].grid(True)

plt.tight_layout()
plt.subplots_adjust(top=0.92)
plt.show()