import math
import numpy as np
import matplotlib.pyplot as plt


def f(x):
    return math.exp(x) - 3 * x

intervals = [(0.6, 0.7), (1.5, 1.6)]

print("1.")

for a, b in intervals:
    print(f"Интервал [{a}, {b}]")
    print(f"f(a) = {f(a):.6f}")
    print(f"f(b) = {f(b):.6f}")
    if f(a) * f(b) > 0:
        print("Корень локализирован\n")
    else:
        print("Корень не локализирован\n")

print("\n2.")

for a, b in intervals:
    c = (a + b) / 2

    print(f"\nИсходный интервал: [{a}; {b}]")
    print(f"Середина c = {c}")
    print(f"f(c) = {f(c):.6f}")

    if f(a) * f(c) < 0:
        new_a, new_b = a, c
    else:
        new_a, new_b = c, b

    print(f"Новый интервал: [{new_a}, {new_b}]")

print("\n3.")

rounded = round(f(c), 3)
abs_err = abs(f(c) - rounded)

if c != 0:
    rel_err = abs_err / abs(c) * 100
else:
    rel_err = 0

print(f"Округленный результат: {rounded:.3f}")
print(f"Абсолютная погрешность: {abs_err:.6f}")
print(f"Относительная погрешность: {rel_err:.6f}")

print("\n4.")
print("Чем шире изначальный интервал, тем больше интераций требуется для получения нужной точности. Метод устойчив при неприрывности функции и наличии смены знака на концах интервала")

x = np.linspace(0, 2, 500)
y = np.exp(x) - 3 * x

plt.plot(x, y)
plt.axhline(0, color="black", linewidth = 1)
plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("График")
plt.grid()
plt.legend()
plt.show()