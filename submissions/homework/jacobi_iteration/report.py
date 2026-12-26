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


def jacobi(A,b,eps,max_iter,x0=None):
    d = A.diagonal()
    if (d==0).any():
        raise ValueError('Нулевая диагональ')
    x = np.zeros(len(b)) if x0 is None else x0.copy()
    rows = []
    for k in range(1,max_iter+1):
        y = x + (b-A@x)/d
        step = np.max(abs(y-x))
        residual = np.max(abs(A@y-b))
        rows.append((k,residual,step))
        x = y
        if max(step,residual)<eps:
            return x,np.array(rows),'сошёлся'
        if residual>1e100:
            return x,np.array(rows),'расходится'
    return x,np.array(rows),'лимит'


def experiment(A,b,name,eps,limit,ax,x0=None):
    diagonal = abs(A.diagonal())
    off = abs(A).sum(1)-diagonal
    rho = max(abs(np.linalg.eigvals(np.eye(len(b))-A/A.diagonal()[:,None])))
    print(name,'ρ =',round(rho,8),'строго доминируют строки',np.where(diagonal>off)[0]+1)
    if len(b)==4:
        print('Диагональ и сумма остальных',np.c_[diagonal,off],sep='\n')
    sol,rows,status = jacobi(A,b,eps,limit,x0)
    print(status,len(rows),'невязка и шаг',rows[-1,1:])
    np.savetxt(out.parent/(name+'.csv'),rows,delimiter=',',header='k,residual,step',comments='',fmt=['%d','%.12e','%.12e'])
    ax.semilogy(rows[:,0],rows[:,1],label='Невязка')
    ax.semilogy(rows[:,0],rows[:,2],label='Шаг',ls='--')
    ax.set(xlabel='Итерация',title=name)
    ax.legend()
    if status=='сошёлся':
        assert np.allclose(sol,np.linalg.solve(A,b),atol=1e-8)
    return sol


fig,axes=plt.subplots(2,2,figsize=(10,7))
for i,n in enumerate([20,50]):
    h=1/(n+1)
    grid=np.arange(1,n+1)*h
    A=(2*np.eye(n)-np.eye(n,k=1)-np.eye(n,k=-1))/h**2
    exact=grid*(1-grid)/2
    u=experiment(A,np.ones(n),'N'+str(n),1e-8,30000,axes[i,1])
    print('Максимальная ошибка',np.max(abs(u-exact)))
    axes[i,0].plot(grid,exact,label='Точное решение')
    axes[i,0].scatter(grid,u,s=12,label='Якоби',color='tomato')
    axes[i,0].set(xlabel='x',ylabel='u(x)',title=f'{n} внутренних узлов')
    axes[i,0].legend()
save('poisson')
A=np.array([[1,2,-3,1],[4,-1,1,2],[2,3,1,-1],[1,-2,3,5]],float)
b=np.array([5,0,10,3],float)
fig,axes=plt.subplots(2,2,figsize=(10,7))
experiment(A,b,'original',1e-10,500,axes[0,0])
order=[1,0,3,2]
for ax,name,start in zip(axes.flat[1:],['zeros','ones','random'],[np.zeros(4),np.ones(4),np.random.default_rng(0).normal(size=4)]):
    experiment(A[order],b[order],name,1e-10,500,ax,start)
save('permutation')
# Подбираем дополнительную перестановку по спектральному радиусу.
from itertools import permutations
def radius(p):
    M=A[list(p)]
    return max(abs(np.linalg.eigvals(np.eye(4)-M/M.diagonal()[:,None])))
p=list(min(permutations(range(4)),key=radius))
print('Дополнительный порядок',np.array(p)+1)
fig,ax=plt.subplots()
print('Решение',experiment(A[p],b[p],'best',1e-10,500,ax))
save('best')
