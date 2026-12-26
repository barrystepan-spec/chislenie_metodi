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


from math import exp, log2, ceil


def bisection(f, a, b, eps, max_iter=100, check_residual=False):
    if not (a < b and eps > 0) or f(a)*f(b) > 0:
        raise ValueError('Нужен корректный отрезок со сменой знака')
    log = []
    for x in (a, b):
        if f(x) == 0:
            return x, log
    for k in range(1, max_iter+1):
        m = (a+b)/2
        if f(m) == 0:
            a = b = m
        elif f(a)*f(m) < 0:
            b = m
        else:
            a = m
        # В журнале показан оставшийся отрезок и его новая середина.
        c = (a+b)/2
        log.append((k,a,b,c,f(c),b-a))
        if b-a < eps and (not check_residual or abs(f(c)) < eps):
            return c, log
    raise ArithmeticError('Лимит итераций')


f = lambda x: x**3-2*x-5
print('1. f(2), f(3)',f(2),f(3))
x, rows = bisection(f,2,3,1e-6,check_residual=True)
print(' k       a             b             c           f(c)          b-a')
for row in rows:
    print('%2d  %.10f  %.10f  %.10f  % .4e  %.4e' % row)
print('Впервые ширина < 1e-6', next(r[0] for r in rows if r[-1]<1e-6), 'теория',ceil(log2(1e6)))
assert abs(f(x)) < 1e-6
g = lambda x: x**3-4*x
print('2. Отрезок, корень, эталон, ошибка, итерации')
for z in [-2,0,2]:
    x, rows = bisection(g,z-.5,z+.5,1e-8)
    print((z-.5,z+.5), x,z,abs(x-z),len(rows))
print('Весь отрезок',bisection(g,-3,3,1e-8)[0])
h = lambda x: exp(x)-3*x
print('3. f(0), f(1)',h(0),h(1))
eps = [10.**(-k) for k in range(2,11,2)]
steps = []
print('eps    шаги  ширина   невязка   теория')
for e in eps:
    x, rows = bisection(h,0,1,e)
    steps.append(len(rows))
    print(f'{e:.0e} {len(rows):4d} {rows[-1][-1]:.3e} {abs(h(x)):.3e} {ceil(log2(1/e))}')
    assert len(rows)==ceil(log2(1/e))
fig, ax = plt.subplots(1,2,figsize=(10,3.8))
grid = np.linspace(-3,3,401)
ax[0].plot(grid,g(grid))
ax[0].axhline(0,color='black',lw=.8)
ax[0].scatter([-2,0,2],[0]*3,color='tomato')
ax[0].set(xlabel='x',ylabel='x³ − 4x',title='Три корня')
ax[1].semilogx(eps,steps,'o-')
ax[1].invert_xaxis()
ax[1].set(xlabel='Допуск ε',ylabel='Деления',title='Точность и затраты')
save('bisection')
