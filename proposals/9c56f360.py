def solve(x):
    for r in x:
        while any(r[i:i+2]==[0,3] for i in range(len(r)-1)):
            for i in range(len(r)-1):
                if r[i:i+2]==[0,3]:
                    r[i:i+2]=[3,0]
    return x
