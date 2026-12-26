import numpy as np


def gauss_solve(A,b,pivot=True):
    m = np.column_stack((A,b)).astype(float)
    swaps = 0
    n = len(b)
    print('Расширенная матрица',m,sep='\n')
    for k in range(n):
        best = k+np.argmax(abs(m[k:,k])) if pivot else k
        if best!=k:
            m[[best,k]]=m[[k,best]]
            swaps+=1
            print('Обмен',k+1,best+1)
        if abs(m[k,k])<1e-14:
            raise ValueError('Нулевой ведущий элемент')
        for i in range(k+1,n):
            factor = m[i,k]/m[k,k]
            m[i,k:] -= factor*m[k,k:]
            print(f'Строка {i+1}, множитель {factor:.6g}',m,sep='\n')
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i]=(m[i,-1]-m[i,i+1:n]@x[i+1:])/m[i,i]
    return x,swaps


for label,rows,rhs in [
    ('1',[[2,4,-2],[1,3,1],[3,5,-3]],[2,7,1]),
    ('2A',[[10,2,1],[1,8,2],[2,1,12]],[13,11,15]),
    ('2B',[[1,2,10],[2,8,1],[12,1,2]],[13,11,15])]:
    A,b = np.array(rows,float),np.array(rhs,float)
    diag = abs(A.diagonal())
    off = abs(A).sum(1)-diag
    print('Система',label,'диагональ, сумма остальных, строгое преобладание')
    for d,s in zip(diag,off):
        print(d,s,d>s)
    print('det, rank, cond₂',np.linalg.det(A),np.linalg.matrix_rank(A),np.linalg.cond(A))
    ref = np.linalg.solve(A,b)
    print('NumPy',ref)
    for pivot in [False,True]:
        print('Выбор ведущего элемента',pivot)
        x,swaps = gauss_solve(A,b,pivot)
        print('x',x,'обменов',swaps,'совпадает',np.allclose(x,ref))
        print('Ax',A@x,'b',b,'ошибка ∞',np.max(abs(x-ref)))
        assert np.allclose(A@x,b)
