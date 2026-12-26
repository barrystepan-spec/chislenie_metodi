import numpy as np
from decimal import Decimal

np.set_printoptions(precision=5, suppress=True)

def task1():
    # В памяти C последняя ось меняется быстрее всего. Шаги в байтах равны размеру элемента, умноженному соответственно на 20, 5 и 1.
    a = np.arange(60).reshape(3,4,5)
    print(a.shape, a.ndim, a.size, a.dtype, a.strides, a.flags.c_contiguous)

def task2():
    # Оператор / даёт дробный тип, // для целых округляет вниз до целого. После 127 в int8 происходит переполнение с переходом к −128.
    a = np.array([1,2,3,4])
    for b in (a, a/2, a//2, a/2.0, np.array([1,2,3], dtype=np.int8)+127):
        print(b, b.dtype)

def task3():
    # Число 0,1 имеет бесконечную двоичную запись. Литерал Python уже округлён до float64, поэтому при вычитании получается ноль и делить на него нельзя. Для сравнения использую точное десятичное значение.
    errors = []
    for t in (np.float32, np.float64):
        x = float(t(.1))
        e = abs(Decimal.from_float(x)-Decimal('0.1'))
        errors.append(e)
        print(t.__name__, repr(x), f'{x-.1:.20e}', 'точная десятичная ошибка', e)
    print('Отношение ошибок', errors[0]/errors[1])

def task4():
    # Объём данных равен size × itemsize. Замена float64 на float32 экономит 4 млн байт на миллионе элементов.
    for a in (np.zeros((2,3)), np.zeros((2,3),'f4'), np.ones((2,3),'i2'), np.full((2,3),7,'u1')):
        print(a, a.dtype, a.nbytes, 'экономия на миллионе', (8-a.itemsize)*10**6)

def task5():
    # reshape сохраняет число элементов. Обратная развёртка возвращает исходный порядок.
    a = np.arange(24)
    for shape in [(4,6),(2,3,4),(2,2,6),(24,)]:
        b = a.reshape(shape)
        print(b, b.shape, np.array_equal(a,b.ravel()))

def task6():
    # flatten создаёт копию. Здесь ravel разделяет память с исходным массивом, поэтому только 888 попадает в оригинал.
    a = np.arange(12).reshape(3,4)
    f, r = a.flatten(), a.ravel()
    print(f.base, r.base)
    f[0], r[1] = 999, 888
    print(a, f, r)

def task7():
    # Новая ось имеет длину один, squeeze убирает её. Строка и столбец при сложении дают таблицу попарных сумм.
    v = np.arange(5)
    c, r = v[:,None], v[None,:]
    a = np.arange(6).reshape(2,3)
    for b in (v,c,r,c.squeeze(),a,a.T,c+r):
        print(b, b.shape)

def task8():
    # Транспонирование меняет местами шаги и размеры. Изменение B[0,1] видно в A[1,0], поскольку память общая.
    a = np.arange(6).reshape(2,3)
    b = a.T
    print(b.base, np.shares_memory(a,b))
    b[0,1] = 999
    for m in (a,b):
        print(m, m.shape, m.strides)

def task9():
    # Для @ должны совпасть внутренние размеры. Для * последние размеры 3 и 2 несовместимы. Умножение слева на диагональную матрицу масштабирует строки.
    a, b = np.arange(6).reshape(2,3), np.arange(6).reshape(3,2)
    d = np.diag([2,3])
    for m in (a@b,a.T@b.T,a*a,d@a):
        print(m, m.shape)

def task10():
    # Ось 0 сворачивает строки, оставляя ответ по каждому столбцу. Ось 1 даёт ответ по строкам, argmax возвращает позицию максимума.
    m = np.arange(12).reshape(3,4)
    print(m)
    for axis in (0,1):
        for op in (np.sum,np.mean,np.argmax):
            print(axis, op.__name__, op(m,axis=axis))

def task11():
    # Формы (3,) и (1,3) совместимы с (5,3). Для нормировки строк нужен столбец (5,1), поскольку (5,) не согласуется с последней осью.
    x = np.random.default_rng(42).normal(size=(5,3))
    for keep in (False,True):
        m = x.mean(axis=0,keepdims=keep)
        s = x.std(axis=1,keepdims=keep)
        print(m,m.shape,s,s.shape,x-m)
    z = (x-x.mean(axis=1,keepdims=True))/s
    print(z,z.mean(1),z.std(1))

def task12():
    # Обычный срез разделяет данные. copy изолирует дальнейшие изменения.
    a = np.arange(10)
    b = a[2:5]
    c = b.copy()
    b[0] = 999
    c[0] = -1
    print(a,b,c,np.shares_memory(a,b),np.shares_memory(a,c))

def task13():
    # Маски объединяю через & со скобками вокруг каждого сравнения. and требует единственного логического значения.
    a = np.random.default_rng(0).normal(size=20)
    print(a,(a>0).sum(),((a>-1)&(a<1)).sum())
    print(a[[0,5,10,15]],a[abs(a)>2])
    a[a<0] = 0
    print(a)

def task14():
    # Разность форм (100,1,3) и (1,100,3) даёт вектор каждой пары. Норма симметрична и равна нулю для совпадающих точек.
    x = np.random.default_rng(1).normal(size=(100,3))
    z = (x-x.mean(0))/x.std(0)
    d = np.linalg.norm(z[:,None,:]-z[None,:,:],axis=2)
    print(z.mean(0),z.std(0),d.shape,d[:4,:4])
    print(np.allclose(d,d.T),np.allclose(d.diagonal(),0))

def task15():
    # Выброс в строке 7 столбца 2 обнаружен по отклонению более трёх стандартных отклонений. Подставляю среднее этого датчика без выброса. Двойное транспонирование и восстановление формы сохраняют данные. После стандартизации средние близки к нулю, стандартные отклонения равны единице.
    raw = np.random.default_rng(42).normal(20,2,(30,4))
    raw[7,2] = 100
    print(raw.shape,raw.mean(0),raw.std(0))
    bad = abs(raw-raw.mean(0))>3*raw.std(0)
    print(np.argwhere(bad),raw[bad])
    raw[bad] = np.nan
    x = np.where(np.isnan(raw),np.nanmean(raw,0),raw)
    y = x.T.T.ravel().reshape(x.shape)
    print(x.T.shape,x.T.T.shape,x.ravel().shape,y.shape,np.array_equal(x,y))
    print(y[7],y.mean(0),y.std(0))
    z = (y-y.mean(0))/y.std(0)
    print(z.shape,z.mean(0),z.std(0))
    assert np.allclose(z.mean(0),0) and np.allclose(z.std(0),1)

if __name__ == '__main__':
    for i in range(1,16):
        print('Задание',i)
        globals()[f'task{i}']()
