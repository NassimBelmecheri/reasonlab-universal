def solve(x):
    n=len(x)
    return [[x[i%n][j%n] if len(set(x[i//n]))==1 or len({r[j//n] for r in x})==1 else 0
             for j in range(n*n)] for i in range(n*n)]
