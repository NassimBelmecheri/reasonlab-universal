def solve(x):
    c={ (5,5,5):1,(5,5,0):2,(0,5,5):3 }[tuple(x[1][1:4])]
    return [[c if a else 0 for a in r[5:8]] for r in x[1:4]]
