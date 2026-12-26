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


from math import sin, cos


def newton(f, df, x, eps=1e-10):
    rows = []
    for k in range(1,101):
        slope = df(x)
        if abs(slope)<1e-15:
            raise ArithmeticError('Слишком мала производная')
        y = x-f(x)/slope
        rows.append((k,x,slope,y-x,y,f(y)))
        if abs(y-x)<eps:
            return y,rows
        if k>=2 and y==rows[-2][1]:
            return None,rows
        x = y
    raise ArithmeticError('Лимит итераций')


def secant(f,a,b,eps=1e-10):
    rows = []
    for k in range(1,101):
        if f(b)==0:
            return b,rows
        s = (f(b)-f(a))/(b-a)
        if s==0:
            raise ArithmeticError('Горизонтальная секущая')
        y = b-f(b)/s
        rows.append((k,b,s,y-b,y,f(y)))
        if abs(y-b)<eps:
            return y,rows
        a,b = b,y
    raise ArithmeticError('Лимит итераций')


def bisect(f,a,b,eps=1e-10):
    assert f(a)*f(b)<0
    rows = []
    while b-a>eps:
        m = (a+b)/2
        rows.append((a,b,m,f(m)))
        if f(m)==0:
            return m,rows
        if f(a)*f(m)<0:
            b=m
        else:
            a=m
    return (a+b)/2,rows


def compare(f,df,a,b,start):
    print('Границы',a,b,'значения',f(a),f(b))
    results = [bisect(f,a,b),newton(f,df,start),secant(f,a,b)]
    for name,(root,rows) in zip(['Бисекция','Ньютон','Секущие'],results):
        print(name,'корень',format(root,'.13f'),'шагов',len(rows))
        if name!='Бисекция':
            print('k  x  наклон  шаг  новая точка  невязка со знаком')
            for row in rows:
                print('%d %.12g %.9g %.5g %.13g %.4e'%row)
    assert np.ptp([r[0] for r in results])<1e-10
    print('Отношение числа шагов бисекции к Ньютону',len(results[0][1])/len(results[1][1]))


print('1. Полином')
df = lambda x: 3*x*x-2
compare(lambda x:x**3-2*x-5,df,2,3,2)
print('2. Неудачный старт')
g = lambda x:x**3-2*x+2
print('Ньютон из 0, цикл',newton(g,df,0))
compare(g,df,-2,-1,-2)
x = np.linspace(-3,3,501)
plt.plot(x,g(x))
plt.axhline(0,color='black',lw=.8)
plt.scatter([0,1],[2,1],color='tomato',label='Точки цикла')
plt.xlabel('x')
plt.ylabel('x³ − 2x + 2')
plt.legend()
save('cycle')
print('3. Параметр k, старт Ньютона 1')
for k in [.5,1,2,5]:
    f = lambda x: cos(x)-k*x
    der = lambda x: -sin(x)-k
    if k==.5:
        compare(f,der,0,2,1)
        ref = bisect(f,0,2,1e-15)[0]
        print('Допуск, итерации, отличие от эталона')
        for eps in [1e-4,1e-8,1e-12]:
            root,rows = newton(f,der,1,eps)
            print(eps,len(rows),abs(root-ref))
    root,rows = newton(f,der,1)
    print('k, корень, шаги',k,root,len(rows))
