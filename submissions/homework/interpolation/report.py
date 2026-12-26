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


def linear_interp(x,y,t):
    if t<x[0] or t>x[-1]:
        raise ValueError('Вне таблицы')
    j=max(1,int(np.searchsorted(x,t)))
    return y[j-1]+(t-x[j-1])*(y[j]-y[j-1])/(x[j]-x[j-1])


def lagrange(x,y,t):
    result=0.
    for i,xi in enumerate(x):
        term=y[i]
        for j,xj in enumerate(x):
            if i!=j:
                term=term*(t-xj)/(xi-xj)
        result+=term
    return result


def compare(x,y,points,title,name,f=None):
    grid=np.linspace(x[0],x[-1],601)
    linear=np.array([linear_interp(x,y,t) for t in grid])
    assert np.allclose(linear,np.interp(grid,x,y))
    assert np.allclose(lagrange(x,y,x),y)
    print(title)
    fig,ax=plt.subplots(figsize=(8,4))
    if f:
        ax.plot(grid,f(grid),color='black',lw=3,label='Точное значение')
        print('x       эталон     линейная     ошибка      Лагранж     ошибка')
        errors=[]
        for t in points:
            a,b=linear_interp(x,y,t),lagrange(x,y,t)
            u,v=abs(a-f(t)),abs(b-f(t))
            errors.append((u,v))
            print(f'{t:5.2f} {f(t):11.6f} {a:11.6f} {u:11.6f} {b:11.6f} {v:11.6f}')
        print('Средние абсолютные ошибки',np.mean(errors,axis=0))
    else:
        print('Час, линейная, Лагранж')
        for t in points:
            print(t,round(linear_interp(x,y,t),4),round(lagrange(x,y,t),4))
        for method in (linear_interp,lagrange):
            value=method(x,y,12)
            error=abs(value-23.1)
            print(f'{method.__name__} {value:.1f} °C, Δ={error:.5f}, δ={100*error/23.1:.3f}%')
            ax.scatter(12,value,marker='D',s=55,label=f'{method.__name__} {value:.1f}',zorder=5)
        ax.scatter(12,23.1,marker='x',s=100,color='black',zorder=6,label='Контроль 23.1')
    ax.plot(grid,linear,'--',label='Линейная')
    ax.plot(grid,lagrange(x,y,grid),label='Лагранж')
    ax.scatter(x,y,s=23,color='black',label='Узлы')
    ax.set(title=title,xlabel='x' if f else 'Час',ylabel='y' if f else 'Температура, °C')
    ax.legend(fontsize=8,ncol=2)
    save(name)


compare(np.arange(0,3.1,.5),np.array([1,1.649,2.718,4.482,7.389,12.182,20.086]),
        np.arange(.25,3,.5),'Экспонента','exp',np.exp)
x=np.linspace(-2,2,9)
compare(x,abs(x),[-1.75,-.75,-.25,.25,.75,1.75],'Модуль аргумента','abs',np.abs)
compare(np.array([0,2,4,6,8,10,14,16,18,20,22]),
        np.array([15.2,14.1,13.5,14.8,17.2,20.5,24,23.2,20.1,17.5,15.8]),
        [3,7,12,13,19],'Пропуск в полдень','temperature')
