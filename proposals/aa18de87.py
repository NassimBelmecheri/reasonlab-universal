def solve(x):
    for r in x:
        pos=[j for j,v in enumerate(r) if v]
        if pos:
            for j in range(min(pos),max(pos)):
                r[j]=r[j] or 2
    return x
