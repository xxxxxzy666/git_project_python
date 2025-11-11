#!/usr/bin/env python3
"""简单测试用例"""

from main import NonogramSolver

# 测试一个简单的3x3谜题
row_clues = [
    [1],  # 第0行：一个块，长度为1
    [2],  # 第1行：一个块，长度为2
    [1]   # 第2行：一个块，长度为1
]

col_clues = [
    [1],  # 第0列：一个块，长度为1
    [2],  # 第1列：一个块，长度为2
    [1]   # 第2列：一个块，长度为1
]

solver = NonogramSolver(row_clues, col_clues)
solver.print_clues()

if solver.solve():
    solver.print_grid()
else:
    print("无解!")
    # 打印当前网格状态
    print("\n当前网格状态:")
    for i in range(solver.rows):
        print(f"行 {i}: {solver.grid[i]}")

