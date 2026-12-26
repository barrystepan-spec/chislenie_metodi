import math
import sys
from time import perf_counter
import numpy as np

def total(a):
    s = 0.
    for x in a:
        s += x
    return s

def stats(a):
    avg = total(a)/len(a)
    return avg, math.sqrt(sum((x-avg)**2 for x in a)/len(a))

def clip(a):
    result = []
    for x in a:
        if x < 0:
            result.append(0.)
        elif x > 1:
            result.append(1.)
        else:
            result.append(x)
    return result

def rows(m):
    result = []
    for row in m:
        result.append(total(row))
    return result

def center(m):
    means = [total(col)/len(m) for col in m.T]
    return [[x-means[j] for j,x in enumerate(row)] for row in m]

def peak(a):
    k = 0
    for i,x in enumerate(a):
        if x > a[k]:
            k = i
    return a[k],k

def absolute(a):
    for i,x in enumerate(a):
        if x < 0:
            a[i] = -x
    return a

def measure(fn,a,copy):
    times = []
    for _ in range(3):
        data = a.copy() if copy else a
        start = perf_counter()
        result = fn(data)
        times.append(perf_counter()-start)
        if len(times)<3:
            del result
    return min(times),result

def compare(label,a,loop,vector,copy=False):
    t,x = measure(loop,a,copy)
    u,y = measure(vector,a,copy)
    if label == '11':
        checks = [np.allclose(x[0],y[0]),np.array_equal(x[1],y[1]),np.array_equal(x[2],y[2])]
        print('Суммы, максимумы, индексы', checks, y[1], y[2])
        assert all(checks)
    else:
        assert np.allclose(x,y,atol=1e-12,rtol=0 if label=='2' else 1e-10)
    print(f'{label:12} {t:.7f} {u:.7f} {t/u:8.2f} OK')
    if label == '8':
        print('Байт', sys.getsizeof(x)+sum(map(sys.getsizeof,x)), y.nbytes)
    if label in ('2','7'):
        print(x,y)

def extra(m):
    maxima, indices = zip(*(peak(col) for col in m.T))
    return rows(m), maxima, indices

if __name__ == '__main__':
    rng = np.random.default_rng(42)
    print('Номер         Цикл, с   NumPy, с  Ускорение')
    for n in (100000,1000000,10000000):
        compare('1/'+str(n),rng.normal(size=n),total,np.sum)
    a = rng.normal(size=10**6)
    m = rng.normal(size=(100000,10))
    compare('2',a,stats,lambda x:(x.mean(),x.std()))
    compare('3',a,lambda v:[math.sin(x)+x*x for x in v],lambda x:np.sin(x)+x*x)
    compare('4',a,clip,lambda x:np.clip(x,0,1))
    print('Заменено',((a<0)|(a>1)).sum())
    compare('5',m,rows,lambda x:x.sum(1))
    compare('6',m,center,lambda x:x-x.mean(0))
    compare('7',a,peak,lambda x:(x.max(),x.argmax()))
    compare('8',a,lambda v:[x for x in v if x>0],lambda x:x[x>0])
    compare('9',a,absolute,lambda x:np.abs(x,out=x),True)
    compare('10',a,lambda v:[x for x in v if -1<x<1],lambda x:x[(x>-1)&(x<1)])
    m = np.random.default_rng(42).normal(size=(200000,5))
    compare('11',m,extra,lambda x:(x.sum(1),x.max(0),x.argmax(0)))
