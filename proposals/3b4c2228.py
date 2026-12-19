def solve(x):
    n=sum(x[i][j]==x[i+1][j]==x[i][j+1]==x[i+1][j+1]==3
          for i in range(len(x)-1) for j in range(len(x[0])-1))
    return [[int(i==j<n) for j in range(3)] for i in range(3)]
