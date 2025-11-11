"""
NONOGRAMS (Picross) 求解器
使用约束传播和回溯算法解决数独风格的逻辑谜题

NONOGRAMS 规则说明：
- 有一个网格，每个单元格可以是填充（黑色）或空白（白色）
- 每行和每列都有数字提示，表示该行/列中连续填充块的长度
- 例如，提示 [2, 3] 表示该行有两个连续的填充块，长度分别为2和3，它们之间至少有一个空白单元格
- 目标是根据这些提示，确定每个单元格是填充还是空白
"""

from typing import List, Optional, Tuple


class NonogramSolver:
    """
    NONOGRAMS 求解器类
    
    使用两种算法组合求解：
    1. 约束传播（Constraint Propagation）：通过行和列的约束逐步确定单元格
    2. 回溯算法（Backtracking）：当约束传播无法完全求解时，尝试所有可能
    """
    
    def __init__(self, row_clues: List[List[int]], col_clues: List[List[int]]):
        """
        初始化求解器
        
        Args:
            row_clues: 每行的提示，例如 [[2,1], [1,1]] 表示第一行有两个连续块：2和1
                      空列表 [] 表示该行没有填充块（全部为空白）
            col_clues: 每列的提示，格式与 row_clues 相同
        
        示例：
            row_clues = [[2, 1], [3]] 表示：
            - 第0行：有两个连续填充块，长度分别为2和1（如：██ █）
            - 第1行：有一个连续填充块，长度为3（如：███）
        """
        # 记录网格的行数和列数
        self.rows = len(row_clues)
        self.cols = len(col_clues)
        
        # 保存行和列的提示信息
        self.row_clues = row_clues
        self.col_clues = col_clues
        
        # 初始化网格，所有单元格都是未知状态
        # 单元格状态编码：
        #   0 = 未知（还未确定）
        #   1 = 填充（黑色，需要填充）
        #  -1 = 空白（白色，不需要填充）
        self.grid = [[0 for _ in range(self.cols)] for _ in range(self.rows)]
        
    def is_valid_line(self, line: List[int], clues: List[int]) -> bool:
        """
        检查一行/列是否完全符合提示要求
        
        这个方法用于验证一个已经完全确定的行/列（没有未知单元格）是否满足提示
        
        Args:
            line: 一行或一列的单元格列表，例如 [1, 1, -1, 1, -1]
            clues: 该行/列的提示，例如 [2, 1] 表示两个连续块：长度为2和1
        
        Returns:
            True 如果该行/列完全符合提示，False 否则
        
        示例：
            line = [1, 1, -1, 1, -1], clues = [2, 1] -> True
            line = [1, 1, 1, -1, -1], clues = [2, 1] -> False（只有一个长度为3的块）
        """
        # 如果提示为空，说明该行/列应该全部是空白
        if not clues:
            # 检查是否没有任何填充单元格（cell != 1 表示不是填充）
            return all(cell != 1 for cell in line)
        
        # 扫描行/列，找出所有连续的填充块（值为1的连续单元格）
        blocks = []  # 存储每个连续填充块的长度
        i = 0
        while i < len(line):
            if line[i] == 1:  # 遇到填充单元格
                # 计算这个连续填充块的长度
                count = 0
                while i < len(line) and line[i] == 1:
                    count += 1
                    i += 1
                blocks.append(count)  # 记录这个块的长度
            else:  # 遇到空白或未知单元格，跳过
                i += 1
        
        # 检查找到的连续块序列是否与提示完全匹配
        # 例如：blocks = [2, 1], clues = [2, 1] -> True
        return blocks == clues
    
    def can_be_valid_line(self, line: List[int], clues: List[int]) -> bool:
        """
        检查一行/列是否可能符合提示（考虑未知单元格）
        
        这是一个"乐观"检查：即使行/列中有未知单元格（值为0），也判断当前状态是否仍然可能
        满足提示。如果已经不可能满足提示，则返回 False，用于在回溯时剪枝。
        
        实现思路：
        - 使用递归 + 记忆化搜索（动态规划），逐格扫描。
        - 状态由当前扫描位置 `pos`、已经匹配的提示索引 `clue_idx`、以及当前正在进行的
          连续块长度 `run_len` 组成。
        - 根据当前格子的已知状态（填充/空白/未知）决定是否可以继续当前块、结束当前块
          或者保持为空白。
        """
        # 特殊情况：提示为空，则整行必须为空（不能有已确定的填充单元格）。
        if not clues:
            return all(cell != 1 for cell in line)

        from functools import lru_cache

        n = len(line)

        @lru_cache(None)
        def dfs(pos: int, clue_idx: int, run_len: int) -> bool:
            """递归判断从当前位置开始是否存在满足提示的填法。"""
            # 如果扫描到行尾
            if pos == n:
                if run_len > 0:
                    # 行尾仍在一个块中，必须恰好匹配当前提示长度
                    if clue_idx >= len(clues) or run_len != clues[clue_idx]:
                        return False
                    clue_idx += 1
                # 所有提示都必须刚好用完
                return clue_idx == len(clues)

            cell = line[pos]

            # 如果当前正在构建一个块
            if run_len > 0:
                current_target = clues[clue_idx]
                if run_len < current_target:
                    # 块尚未达到提示长度，当前格子必须继续填充
                    if cell == -1:
                        return False
                    if cell in (0, 1):
                        return dfs(pos + 1, clue_idx, run_len + 1)
                    return False

                # run_len == current_target，说明已经达到提示长度
                # 接下来的格子必须是空白（不能再是填充），然后进入下一个提示
                if cell == 1:
                    return False
                if cell in (0, -1):
                    return dfs(pos + 1, clue_idx + 1, 0)
                return False

            # 当前不在块中
            # 选择一：如果当前格子不是已确定的空白，可以尝试开启下一个块
            if clue_idx < len(clues) and cell != -1:
                # 开启一个新的块，相当于把当前格子视作填充
                if dfs(pos + 1, clue_idx, 1):
                    return True

            # 选择二：把当前格子视作空白（只有在不是已确定填充时才可）
            if cell != 1:
                if dfs(pos + 1, clue_idx, 0):
                    return True

            return False

        return dfs(0, 0, 0)
    
    def find_all_solutions(self, line: List[int], clues: List[int], max_solutions: int = 100) -> List[List[int]]:
        """
        找出一行/列的所有可能解（最多返回max_solutions个）
        
        这个方法用于约束传播，找出所有可能的解，然后只更新那些在所有解中都相同的单元格。
        
        Args:
            line: 一行或一列的单元格列表，可能包含未知单元格（值为0）
            clues: 该行/列的提示
            max_solutions: 最多返回的解的数量（防止组合爆炸）
        
        Returns:
            所有可能的解的列表
        """
        if not clues:
            # 如果提示为空，则整行必须是空白；若已有填充格，说明无解
            if any(cell == 1 for cell in line):
                return []
            return [[-1] * len(line)]
        
        unknown_indices = [i for i, cell in enumerate(line) if cell == 0]
        
        if not unknown_indices:
            if self.is_valid_line(line, clues):
                return [line[:]]
            return []
        
        solutions = []
        
        def backtrack(idx_pos: int):
            if len(solutions) >= max_solutions:
                return
            
            if idx_pos == len(unknown_indices):
                if self.is_valid_line(line, clues):
                    solutions.append(line[:])
                return
            
            pos = unknown_indices[idx_pos]
            
            # 尝试填充
            line[pos] = 1
            if self.can_be_valid_line(line, clues):
                backtrack(idx_pos + 1)
            
            # 尝试空白
            line[pos] = -1
            if self.can_be_valid_line(line, clues):
                backtrack(idx_pos + 1)
            
            # 恢复
            line[pos] = 0
        
        backtrack(0)
        return solutions
    
    def solve_line(self, line: List[int], clues: List[int]) -> Optional[List[int]]:
        """
        尝试求解一行/列，返回完整的解或None
        
        这个方法使用回溯算法来求解单个行/列。它尝试所有可能的组合，直到找到符合提示的解。
        
        Args:
            line: 一行或一列的单元格列表，可能包含未知单元格（值为0）
            clues: 该行/列的提示
        
        Returns:
            如果找到解，返回完整的行/列（所有单元格都已确定）
            如果无解，返回 None
        
        示例：
            line = [0, 0, 0, 0, 0], clues = [2, 1] 
            -> 可能返回 [1, 1, -1, 1, -1]（如果这是唯一解）
        """
        # 如果提示为空，该行/列应该全部是空白
        if not clues:
            return [-1] * len(line)
        
        # 找出所有未知单元格的位置
        unknown_indices = [i for i, cell in enumerate(line) if cell == 0]
        
        # 如果所有单元格都已确定，直接验证并返回
        if not unknown_indices:
            return line if self.is_valid_line(line, clues) else None
        
        # 使用回溯算法尝试所有可能的组合
        # 这是一个内部递归函数，用于回溯搜索
        def backtrack(idx_pos: int) -> Optional[List[int]]:
            """
            回溯函数：递归地尝试为每个未知单元格赋值
            
            Args:
                idx_pos: 当前处理的未知单元格在 unknown_indices 中的索引
            
            Returns:
                如果找到解，返回完整的行/列
                如果无解，返回 None
            """
            # 如果所有未知单元格都已处理完
            if idx_pos == len(unknown_indices):
                # 验证当前行/列是否完全符合提示
                if self.is_valid_line(line, clues):
                    # 返回当前行/列的副本（避免引用问题）
                    return line[:]
                return None
            
            # 获取当前要处理的未知单元格的位置
            pos = unknown_indices[idx_pos]
            
            # 策略1：尝试将该单元格设为填充（值为1）
            line[pos] = 1
            # 如果当前状态可能符合提示（使用乐观检查快速剪枝）
            if self.can_be_valid_line(line, clues):
                # 递归处理下一个未知单元格
                result = backtrack(idx_pos + 1)
                if result:  # 如果找到了解，直接返回
                    return result
            
            # 策略2：尝试将该单元格设为空白（值为-1）
            line[pos] = -1
            # 如果当前状态可能符合提示
            if self.can_be_valid_line(line, clues):
                # 递归处理下一个未知单元格
                result = backtrack(idx_pos + 1)
                if result:  # 如果找到了解，直接返回
                    return result
            
            # 如果两种尝试都失败了，恢复该单元格为未知状态
            line[pos] = 0
            return None
        
        # 从第一个未知单元格开始回溯
        return backtrack(0)
    
    def propagate_constraints(self) -> bool:
        """
        约束传播：尝试通过行和列的约束来确定更多单元格
        
        这是求解器的核心优化策略。它反复地：
        1. 对每一行，尝试求解该行，如果找到唯一解，更新网格
        2. 对每一列，尝试求解该列，如果找到唯一解，更新网格
        3. 重复上述过程，直到没有新的单元格被确定
        
        这种方法可以快速确定很多单元格，避免使用耗时的回溯算法。
        
        Returns:
            True 如果成功完成约束传播（可能在达到最大迭代次数前完成）
            False 如果达到最大迭代次数（可能陷入循环或需要回溯）
        """
        # 标记是否在本轮迭代中有单元格被确定
        changed = True
        # 记录迭代次数，防止无限循环
        iterations = 0
        max_iterations = 1000000000  # 最大迭代次数限制
        
        # 只要还有单元格被确定，就继续迭代
        while changed and iterations < max_iterations:
            changed = False  # 重置标记，假设本轮不会有变化
            iterations += 1
            
            # 步骤1：处理每一行
            # 对每一行，找出所有可能的解，然后只更新那些在所有解中都相同的单元格
            for i in range(self.rows):
                # 复制当前行（避免修改原始网格）
                row = self.grid[i][:]
                # 找出这一行的所有可能解
                solutions = self.find_all_solutions(row, self.row_clues[i], max_solutions=10)
                if solutions:  # 如果找到了解
                    # 找出所有解中都相同的单元格（共同确定的单元格）
                    for j in range(self.cols):
                        if self.grid[i][j] == 0:  # 只处理未知单元格
                            # 检查所有解中该位置的值是否相同
                            first_value = solutions[0][j]
                            if all(sol[j] == first_value for sol in solutions):
                                # 如果所有解中该位置的值都相同，则可以确定
                                self.grid[i][j] = first_value
                                changed = True  # 标记有变化
            
            # 步骤2：处理每一列
            # 对每一列，找出所有可能的解，然后只更新那些在所有解中都相同的单元格
            for j in range(self.cols):
                # 提取当前列（从网格中提取第j列的所有单元格）
                col = [self.grid[i][j] for i in range(self.rows)]
                # 找出这一列的所有可能解
                solutions = self.find_all_solutions(col, self.col_clues[j], max_solutions=10)
                if solutions:  # 如果找到了解
                    # 找出所有解中都相同的单元格（共同确定的单元格）
                    for i in range(self.rows):
                        if self.grid[i][j] == 0:  # 只处理未知单元格
                            # 检查所有解中该位置的值是否相同
                            first_value = solutions[0][i]
                            if all(sol[i] == first_value for sol in solutions):
                                # 如果所有解中该位置的值都相同，则可以确定
                                self.grid[i][j] = first_value
                                changed = True  # 标记有变化
        
        # 返回是否成功完成（未达到最大迭代次数）
        # 如果达到最大迭代次数，可能意味着需要回溯算法
        return iterations < max_iterations
    
    def is_complete(self) -> bool:
        """
        检查网格是否已完全求解（所有单元格都已确定）
        
        Returns:
            True 如果所有单元格都不是未知状态（值为0）
            False 如果还有未知单元格
        """
        # 检查网格中是否还有任何未知单元格（值为0）
        # all() 函数检查所有单元格是否都不等于0
        return all(cell != 0 for row in self.grid for cell in row)
    
    def is_valid(self) -> bool:
        """
        检查当前网格状态是否有效（可能符合所有提示）
        
        这个方法检查当前网格（可能包含未知单元格）是否与所有行和列的提示兼容。
        它不要求网格完全求解，只要求已确定的部分不违反提示。
        
        Returns:
            True 如果当前状态可能符合所有提示
            False 如果当前状态已经违反了某些提示
        """
        # 检查所有行是否可能符合提示
        for i in range(self.rows):
            row = self.grid[i]
            # 如果某行已经不可能符合提示，返回False
            if not self.can_be_valid_line(row, self.row_clues[i]):
                return False
        
        # 检查所有列是否可能符合提示
        for j in range(self.cols):
            # 提取第j列的所有单元格
            col = [self.grid[i][j] for i in range(self.rows)]
            # 如果某列已经不可能符合提示，返回False
            if not self.can_be_valid_line(col, self.col_clues[j]):
                return False
        
        # 如果所有行和列都可能是有效的，返回True
        return True
    
    def solve(self) -> bool:
        """
        主求解函数：使用约束传播和回溯算法求解整个网格
        
        求解策略：
        1. 首先使用约束传播（快速方法）尝试确定尽可能多的单元格
        2. 如果约束传播后网格已完全求解，验证并返回
        3. 如果还有未知单元格，使用回溯算法（慢但完整）继续求解
        
        Returns:
            True 如果找到解
            False 如果无解
        """
        # 步骤1：先进行约束传播，尝试快速确定尽可能多的单元格
        # 如果约束传播失败（达到最大迭代次数），可能意味着谜题无解或需要回溯
        if not self.propagate_constraints():
            return False
        
        # 步骤2：检查约束传播后是否已经完全求解
        if self.is_complete():
            # 如果已完全求解，验证解是否正确
            return self.is_valid()
        
        # 步骤3：如果约束传播无法完全求解，使用回溯算法继续求解
        # 回溯算法会尝试所有可能的组合，直到找到解或确定无解
        return self.backtrack()
    
    def backtrack(self) -> bool:
        """
        回溯算法求解：递归地尝试所有可能的单元格组合
        
        这是求解器的"暴力"方法，当约束传播无法完全求解时使用。
        算法流程：
        1. 找到第一个未知单元格
        2. 尝试将其设为填充（1），如果有效则递归继续
        3. 如果填充失败，尝试将其设为空白（-1），如果有效则递归继续
        4. 如果两种尝试都失败，回溯到上一个状态
        
        这种方法保证能找到解（如果存在），但可能较慢。
        
        Returns:
            True 如果找到解
            False 如果无解
        """
        # 基础情况：如果网格已完全求解，验证解是否正确
        if self.is_complete():
            return self.is_valid()
        
        # 找到第一个未知单元格（值为0的单元格）
        for i in range(self.rows):
            for j in range(self.cols):
                if self.grid[i][j] == 0:  # 找到未知单元格
                    # 策略1：尝试将该单元格设为填充（值为1）
                    self.grid[i][j] = 1
                    # 如果当前状态有效（不违反提示），继续递归求解
                    if self.is_valid() and self.backtrack():
                        # 如果找到了解，返回True（解已保存在self.grid中）
                        return True
                    
                    # 策略2：尝试将该单元格设为空白（值为-1）
                    self.grid[i][j] = -1
                    # 如果当前状态有效，继续递归求解
                    if self.is_valid() and self.backtrack():
                        # 如果找到了解，返回True
                        return True
                    
                    # 如果两种尝试都失败了，恢复该单元格为未知状态
                    # 然后返回False，让上一级回溯尝试其他可能性
                    self.grid[i][j] = 0
                    return False
        
        # 如果没有找到未知单元格（理论上不应该到达这里，因为is_complete()已检查）
        return False
    
    def print_grid(self):
        """
        打印网格的可视化表示
        
        使用以下符号：
        - █ 表示填充单元格（值为1）
        - 空格 表示空白单元格（值为-1）
        - ? 表示未知单元格（值为0）
        
        还会打印行号和列号（取模10，所以只显示0-9）以便查看。
        """
        print("\n解:")
        # 打印列号（顶部）
        print("  ", end="")  # 行号列的对齐空格
        for j in range(self.cols):
            print(f"{j % 10}", end="")  # 只显示个位数（0-9）
        print()  # 换行
        
        # 打印每一行
        for i in range(self.rows):
            print(f"{i % 10} ", end="")  # 打印行号（只显示个位数）
            for j in range(self.cols):
                if self.grid[i][j] == 1:
                    print("█", end="")  # 填充单元格：使用实心方块
                elif self.grid[i][j] == -1:
                    print(" ", end="")  # 空白单元格：使用空格
                else:
                    print("?", end="")  # 未知单元格：使用问号
            print()  # 每行结束后换行
        print()  # 最后再空一行
    
    def print_clues(self):
        """
        打印所有行和列的提示信息
        
        用于在求解前显示谜题的提示，帮助理解题目要求。
        """
        print("行提示:")
        # 打印每一行的提示
        for i, clue in enumerate(self.row_clues):
            print(f"  行 {i}: {clue}")
        
        print("\n列提示:")
        # 打印每一列的提示
        for j, clue in enumerate(self.col_clues):
            print(f"  列 {j}: {clue}")
        print()


def main():
    """
    主函数 - 演示如何使用 NonogramSolver 求解 NONOGRAMS 谜题
    
    这个函数包含两个示例：
    1. 一个简单的 5x5 谜题
    2. 一个更复杂的 10x10 谜题
    
    你可以修改这些提示来求解你自己的谜题。
    """
    # ========== 示例1: 5x5 简单谜题 ==========
    print("=" * 50)
    print("示例 1: 5x5 简单谜题")
    print("=" * 50)
    
    # 定义行提示：每一行是一个列表，表示该行中连续填充块的长度
    # 例如 [2, 1] 表示该行有两个连续块：第一个长度为2，第二个长度为1
    row_clues_1 = [
        [1, 1,2,3,3],  # 第0行：两个块，长度分别为2和1
        [4, 2,8,2],  # 第1行：两个块，每个长度为1
        [3,3,7,2],     # 第2行：一个块，长度为3
        [3, 3,5,4],  # 第3行：两个块，每个长度为1
        [4, 2,3,3],   # 第4行：两个块，长度分别为2和1
        [6, 2,1,6],  # 第0行：两个块，长度分别为2和1
        [8,1,1,7],  # 第1行：两个块，每个长度为1
        [2,7,9],
        [1,1,1,3,3,4],
        [1,1,1,3,2,2],
        [4,5,1],
        [3,7],
        [4,7],
        [14],
        [1,8,3],
        [1,3,2,3],
        [6,2,4,1],
        [4,1,3,1,1],
        [2,1,2,1],
        [1,8,1],
        [2,2,7,1],
        [4,7,1],
        [3,4,7],
        [4,5,6],
        [5,3,5,1]
    ]
    
    # 定义列提示：格式与行提示相同
    col_clues_1 = [
        [4,3,3],     # 第0列：一个块，长度为2
        [7,3],  # 第1列：两个块，长度分别为1和2
        [6,3,3],     # 第2列：一个块，长度为3
        [2,3,1,1,2],  # 第3列：两个块，长度分别为1和2
        [3,3,1,3,1],      # 第4列：一个块，长度为2
        [2,10],
        [2,8,3],
        [4,3,1,6,5],
        [8,2,1,5],
        [4,2,2,1,3],
        [2,4,1,1],
        [2,9],
        [3,3,5,3],
        [6,7,4],
        [4,5,4],
        [5,6,7],
        [4,2,5,6],
        [4,10,6],
        [2,4,1,3,6],
        [3,4,2],
        [3,4,1,2],
        [1,1,5],
        [9,2,1],
        [7],
        [6,3,1]
    ]
    
    # 创建求解器实例
    solver1 = NonogramSolver(row_clues_1, col_clues_1)
    # 打印提示信息，方便查看题目
    solver1.print_clues()
    
    # 尝试求解
    if solver1.solve():
        # 如果找到解，打印结果
        solver1.print_grid()
    else:
        # 如果无解，打印提示信息
        print("无解!")
    
    # ========== 示例2: 10x10 更复杂的谜题 ==========
    print("\n" + "=" * 50)
    print("示例 2: 10x10 复杂谜题")
    print("=" * 50)
    
    # 定义更复杂的行提示（10行）
    row_clues_2 = [
        [3, 2],      # 第0行：两个块，长度分别为3和2
        [2, 2],      # 第1行：两个块，每个长度为2
        [1, 1],      # 第2行：两个块，每个长度为1
        [2, 2, 2],   # 第3行：三个块，每个长度为2
        [1, 1, 1, 1], # 第4行：四个块，每个长度为1
        [2, 2, 2],   # 第5行：三个块，每个长度为2
        [1, 1],      # 第6行：两个块，每个长度为1
        [2, 2],      # 第7行：两个块，每个长度为2
        [3, 2],      # 第8行：两个块，长度分别为3和2
        [5]          # 第9行：一个块，长度为5
    ]
    
    # 定义更复杂的列提示（10列）
    col_clues_2 = [
        [2, 2],      # 第0列：两个块，每个长度为2
        [1, 1, 1],   # 第1列：三个块，每个长度为1
        [2, 2, 1],   # 第2列：三个块，长度分别为2、2、1
        [1, 1, 1, 1], # 第3列：四个块，每个长度为1
        [2, 2, 2],   # 第4列：三个块，每个长度为2
        [2, 2, 2],   # 第5列：三个块，每个长度为2
        [1, 1, 1, 1], # 第6列：四个块，每个长度为1
        [2, 2, 1],   # 第7列：三个块，长度分别为2、2、1
        [1, 1, 1],   # 第8列：三个块，每个长度为1
        [2, 2]       # 第9列：两个块，每个长度为2
    ]
    
    # 创建求解器实例
    solver2 = NonogramSolver(row_clues_2, col_clues_2)
    # 打印提示信息
    solver2.print_clues()
    
    # 尝试求解
    if solver2.solve():
        # 如果找到解，打印结果
        solver2.print_grid()
    else:
        # 如果无解，打印提示信息
        print("无解!")


if __name__ == "__main__":
    main()

