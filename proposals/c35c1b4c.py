def solve(x):
    c=max(set(sum(x,[]))-{0},key=sum(x,[]).count)
    for r in x:
        for i,a in enumerate(r):
            if a==c:
                r[-i-1]=c
    return x
