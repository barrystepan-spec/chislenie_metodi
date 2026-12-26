from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent / 'screens'
out.mkdir(exist_ok=True)
plt.rcParams.update({'axes.grid': True, 'grid.alpha': .22, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 130, 'font.size': 10})


def save(name):
    plt.tight_layout()
    plt.savefig(out / (name + '.png'), bbox_inches='tight')
    plt.close()


from math import exp, log, ceil, log2
from decimal import Decimal as D


def f(x):
    return exp(x) - 3*x


def refine(a, b):
    for _ in range(50):
        m = (a+b)/2
        if f(m) == 0:
            return m
        if f(a)*f(m) < 0:
            b = m
        else:
            a = m
    return (a+b)/2


print("Минимум", log(3), f(log(3)), "Концы", f(0), f(2))
grid = np.linspace(0, 2, 401)
plt.plot(grid, np.exp(grid)-3*grid, label='exp(x) − 3x')
plt.axhline(0, color='black', lw=.8)
for a, b in [(0.61, 0.629), (1.506, 1.519)]:
    assert f(a)*f(b) < 0
    m = (D(str(a))+D(str(b)))/2
    c = float(m)
    approx = m.quantize(D('0.001'), rounding='ROUND_HALF_UP')
    root = refine(a,b)
    print(f'[{a}, {b}]   f(a)={f(a):.9f}   f(b)={f(b):.9f}')
    print('Середина', m, 'f(m)', f(c), 'Новый отрезок', (a,c) if f(a)*f(c)<0 else (c,b))
    print('До тысячных', approx, 'Δ округления', abs(m-approx),
          'δ, %', round(100*abs(m-approx)/abs(m), 7))
    print(f'Эталон {root:.12f}, ошибка середины {abs(c-root):.9g}, после округления {abs(float(approx)-root):.9g}')
    print('Делений до ширины 1e-6', ceil(log2((b-a)/1e-6)))
    plt.axvspan(a,b,color='orange',alpha=.4)
    plt.scatter(root,0,color='darkred',zorder=4)
    plt.annotate(f'{root:.6f}',(root,0),xytext=(7,10),textcoords='offset points')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Два пересечения с осью x на [0, 2]')
plt.legend()
save('roots')
