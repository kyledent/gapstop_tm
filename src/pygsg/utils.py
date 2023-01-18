from numpy import array
def factorize(n):
    res = []
    d = 2
    while d*d <= n:
        while n % d == 0:
            n //= d
            res.append(d)
        if d == 2: d = 3
        else: d += 2
    res.append(n)
    return array(res)