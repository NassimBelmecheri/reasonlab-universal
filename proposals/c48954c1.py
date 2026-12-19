def solve(x):
    return [r[::-1]+r+r[::-1] for r in x[::-1]+x+x[::-1]]
