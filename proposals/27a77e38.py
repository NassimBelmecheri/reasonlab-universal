def solve(x):
    n=len(x)
    a=sum(x[:n//2],[])
    x[-1][n//2]=max(a,key=a.count)
    return x
