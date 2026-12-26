from decimal import Decimal as D, getcontext

getcontext().prec = 35
a, bound = D('81.359'), D('0.04')
print('17. Интервал', a-bound, a+bound)
for k in range(4):
    print('Знаков после запятой', k, 'допуск', D('0.5')*D(10)**(-k),
          'гарантия', bound <= D('0.5')*D(10)**(-k))
x, y = D('35.49'), D('1.27')
error = D('0.002') + D('0.003')
for name, value in [('18. Сумма', x+y), ('Разность', x-y)]:
    print(name, value, '±', error, 'границы', value-error, value+error)
exact = D(2)/3 * (2*D(2).sqrt()-1)
delta = abs(exact-D('1.2188'))
print('27. Интеграл', exact)
print('Абсолютная ошибка', delta, 'относительная', delta/exact, 'в %', 100*delta/exact)
