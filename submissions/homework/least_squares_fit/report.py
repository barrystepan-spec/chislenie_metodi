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


def least_squares_linear(x,y,w=None):
    if w is None:
        w=np.ones_like(x)
    xm,ym=np.average(x,weights=w),np.average(y,weights=w)
    slope=np.sum(w*(x-xm)*(y-ym))/np.sum(w*(x-xm)**2)
    return slope,ym-slope*xm


def metrics(y,p):
    return 1-np.sum((y-p)**2)/np.sum((y-y.mean())**2),np.sqrt(np.mean((y-p)**2))


rng=np.random.default_rng(3)
x=rng.uniform(0,10,25)
s=np.repeat([.5,3.],[10,15])
y=4*x-1+np.r_[rng.normal(0,.5,10),rng.normal(0,3,15)]
grid=np.linspace(0,10,201)
fig,(left,right)=plt.subplots(1,2,figsize=(11,4))
for v,marker in [(.5,'o'),(3,'^')]:
    left.scatter(x[s==v],y[s==v],marker=marker,label=f'σ = {v}')
left.plot(grid,4*grid-1,'k--',label='Истина')
print('1. Метод   a   b   R²   RMSE   разброс остатков по группам')
for label,w,marker in [('Обычный',np.ones(25),'o'),('Взвешенный',1/s**2,'x')]:
    a,b=least_squares_linear(x,y,w)
    assert np.allclose([a,b],np.polyfit(x,y,1,w=np.sqrt(w)))
    p=a*x+b
    print(label,np.round([a,b,*metrics(y,p),np.std((y-p)[:10]),np.std((y-p)[10:])],6))
    left.plot(grid,a*grid+b,label=label)
    right.scatter(x,y-p,marker=marker,label=label)
print('Истина 4 −1')
left.set(xlabel='x',ylabel='y',title='Линейные модели')
right.axhline(0,color='gray')
right.set(xlabel='x',ylabel='y − прогноз',title='Остатки')
left.legend()
right.legend()
save('weights')

rng=np.random.default_rng(4)
x=rng.uniform(-3,3,50)
y=x**3-2*x**2+x+5+rng.normal(0,2,50)
grid=np.linspace(-3,3,301)
fig,axes=plt.subplots(2,2,figsize=(10,7))
ax=axes[0,0]
ax.scatter(x,y,color='gray',s=10)
print('2. Степень  R²  RMSE  прогноз(4)  коэффициенты от старшего')
for k in range(1,6):
    poly=np.poly1d(np.polyfit(x,y,k))
    print(k,*np.round([*metrics(y,poly(x)),poly(4)],6),np.round(poly.c,4))
    ax.plot(grid,poly(grid),label=str(k))
    if k%2:
        panel=axes.flat[(k+1)//2]
        panel.scatter(x,y-poly(x),s=16)
        panel.axhline(0,color='gray')
        panel.set(title=f'Остатки, степень {k}',xlabel='x',ylabel='y − прогноз')
ax.set(title='Полиномы',xlabel='x',ylabel='y')
ax.legend(ncol=3,fontsize=8)
save('polynomials')

rng=np.random.default_rng(5)
x1,x2=rng.uniform(0,5,(2,100))
X=np.column_stack([np.ones(100),x1,x2])
y=2*x1+3*x2+4+rng.normal(size=100)
beta=np.linalg.solve(X.T@X,X.T@y)
ref=np.linalg.lstsq(X,y,rcond=None)[0]
assert np.allclose(beta,ref)
truth=np.array([4,2,3])
print('3. МНК, NumPy, эталон, абсолютная ошибка')
print(np.c_[beta,ref,truth,abs(beta-truth)])
p=X@beta
print('R², RMSE',np.round(metrics(y,p),6))
fig,(a,b)=plt.subplots(1,2,figsize=(10,4))
a.scatter(p,y,s=15)
a.plot([p.min(),p.max()],[p.min(),p.max()],'k--')
a.set(xlabel='Прогноз',ylabel='Наблюдение',title='Два фактора')
b.scatter(p,y-p,s=15)
b.axhline(0,color='gray')
b.set(xlabel='Прогноз',ylabel='y − прогноз',title='Остатки')
save('regression')
