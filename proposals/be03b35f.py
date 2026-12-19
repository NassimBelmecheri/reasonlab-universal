def solve(x):
    k=sum(sum(r[:2]) for r in x[:2])
    return [[k-x[i][j]-x[i+3][j]-x[i][j+3] for j in range(2)] for i in range(2)]
