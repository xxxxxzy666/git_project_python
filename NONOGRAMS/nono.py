
import numpy as np
import math

WEIGHTS = {
    'O_BASIC': 1,      # 基础强制推理 (合并 O1 & O2) - 填色/留白的统一计数
    'W_SIZE': 0.5 ,
    'INITIAL_ARRANGEMENTS_LOG2': 1 ,
    'LOG2_TOTAL_ARRANGEMENTS': 10,           # 尺寸惩罚因子 - 网格越大，基础难度越高
}

UNKNOWN = 0   # 未知状态 - 需要进一步推理确定
FILLED = 1    # 填充状态 - 该格子应该被涂黑
EMPTY = -1    # 空白状态 - 该格子应该留白

# 棋盘状态常量
UNKNOWN = 0
FILLED = 1
EMPTY = -1


# ====================================================================
# 2. LineSolver 类 - 单行/单列求解器
# ====================================================================
# 
# LineSolver 类负责求解单个行或列的确定性状态。
# 它通过生成所有可能的排列，然后求交集来确定哪些格子是确定的。
# 
# 核心算法：
# 1. 生成所有满足提示的合法排列
# 2. 根据已知状态过滤不可能的排列
# 3. 对所有剩余排列求交集，找出确定的格子
# 4. 统计使用的解题技巧次数

class LineSolver:
 
    def __init__(self, line, hints):
        """
        初始化 LineSolver
        
        Args:
            line: numpy数组，表示当前行/列的状态
            hints: 列表，表示该行/列的提示（连续块的长度）
            
        示例：
            line = [0, 0, 0, 0, 0]  # 5个未知格子
            hints = [2, 1]          # 提示：一个长度为2的块，一个长度为1的块
        """
        self.line = line.tolist()  # 将numpy数组转换为Python列表
        self.hints = hints         # 保存提示信息
        self.length = len(line)    # 行/列的长度

        self.possible_arrangements = []  # 存储所有可能的合法排列
        self.new_line = line.copy()        # 复制当前状态，用于存储结果
        self.contradiction_found = False   # 标记是否发现矛盾

        # 初始化各种解题技巧的计数器
        self.logic_counts = {
            'O_BASIC': 0,   # 合并的基础计数（原 O1_OVERLAP + O2_EXCLUSION）
            'O4_BLOCK_FIT': 0    # 块匹配计数
        }

    def _generate_arrangements(self, hint_idx, start_pos, current_arrangement):
        """
        递归函数：生成所有满足提示的合法排列
        
        这是核心的排列生成算法，使用递归回溯来构建所有可能的行/列状态。
        
        算法思路：
        1. 从左到右扫描，尝试放置每个提示块
        2. 对于每个块，尝试所有可能的起始位置
        3. 确保块之间有至少一个空白格分隔
        4. 检查当前片段是否与已知状态冲突
        
        Args:
            hint_idx: 当前处理的提示块索引
            start_pos: 当前扫描的起始位置
            current_arrangement: 当前已构建的排列片段
            
        示例：
            hints = [2, 1], length = 5
            可能的排列：
            - [1, 1, -1, 1, -1]  (██ █ )
            - [1, 1, -1, -1, 1]  (██  █)
            - [-1, 1, 1, -1, 1]  ( ██  █)
            - ...
        """
        # 基础情况1：所有提示块都已处理完
        if hint_idx == len(self.hints):
            # 计算还需要多少空白格来填充到行尾
            padding_needed = self.length - len(current_arrangement)
            if padding_needed >= 0:
                # 在末尾添加所需的空白格
                final_arrangement = current_arrangement + [EMPTY] * padding_needed
                # 确保长度正确（安全检查）
                if len(final_arrangement) == self.length:
                    self.possible_arrangements.append(final_arrangement)
            return

        # 基础情况2：没有提示，整行都应该是空白
        if not self.hints:
            final_arrangement = [EMPTY] * self.length
            self.possible_arrangements.append(final_arrangement)
            return

        # 获取当前要处理的块大小
        block_size = self.hints[hint_idx]
        
        # 计算剩余空间需求：确保后面的块也能放得下
        if hint_idx < len(self.hints) - 1:
            # 如果后面还有块，需要为它们预留空间
            # 剩余块的总长度
            remaining_blocks_sum = sum(self.hints[hint_idx + 1:])
            # 剩余块之间的间隙数量（n个块之间有n-1个间隙）
            remaining_gaps = len(self.hints[hint_idx + 1:]) - 1
            # 剩余块所需的最小空间 = 块长度总和 + 间隙数量
            min_required_for_remaining = remaining_blocks_sum + remaining_gaps
            # 当前块后需要：1个分隔空白 + 剩余块所需空间
            space_needed_after_block = 1 + min_required_for_remaining
        else:
            # 这是最后一个块，后面不需要预留空间
            space_needed_after_block = 0
        
        # 计算当前块可以放置的最大起始位置
        # 约束条件：当前块 + 后续所需空间 <= 总行长度
        # 即：start_pos + block_size + space_needed_after_block <= self.length
        max_start = self.length - block_size - space_needed_after_block
        
        # 剪枝：如果最大起始位置小于当前扫描位置，直接返回
        if max_start < start_pos:
            return

        # 尝试所有可能的起始位置
        for pos in range(start_pos, max_start + 1):
            
            # 计算当前块前的空白数量
            empty_prefix_count = pos - start_pos
            # 构建当前块的内容（全为填充状态）
            block_content = [FILLED] * block_size

            # 如果不是最后一个块，需要添加分隔空白
            if hint_idx < len(self.hints) - 1:
                gap_suffix = [EMPTY]    # 分隔空白
                next_start_pos = pos + block_size + 1  # 下一个块从当前块结束后的下一个位置开始
            else:
                # 最后一个块，不需要分隔空白
                gap_suffix = []
                next_start_pos = pos + block_size

            # 构建当前片段：前缀空白 + 当前块 + 后缀空白
            current_fragment = [EMPTY] * empty_prefix_count + block_content + gap_suffix
            
            # 验证当前片段是否与已知状态冲突
            is_valid_fragment = True
            for i in range(len(current_fragment)):
                line_idx = start_pos + i
                # 检查是否与已知状态冲突
                if (line_idx < self.length and 
                    self.line[line_idx] != UNKNOWN and 
                    self.line[line_idx] != current_fragment[i]):
                    # 发现冲突，这个片段无效
                    is_valid_fragment = False
                    break

            # 如果片段有效，继续递归处理下一个块
            if is_valid_fragment:
                new_arrangement = current_arrangement + current_fragment
                self._generate_arrangements(hint_idx + 1, next_start_pos, new_arrangement)

    def _filter_arrangements_by_known_cells(self):
        """
        根据已知状态过滤排列（O4 块匹配逻辑）
        
        这个方法实现了 O4 块匹配技巧：
        - 检查每个生成的排列是否与当前已知的格子状态一致
        - 如果某个排列与已知状态冲突，则排除该排列
        - 统计使用了多少次块匹配技巧
        
        O4 技巧的原理：
        如果某个格子已经被确定为填充或空白，那么所有包含相反状态的排列都是无效的。
        通过过滤掉这些无效排列，我们可以缩小解空间。
        
        Returns:
            过滤后的合法排列列表
        """
        filtered = []
        for arr in self.possible_arrangements:
            is_valid = True
            for i in range(self.length):
                known_state = self.line[i]
                arr_state = arr[i]
                if known_state != UNKNOWN and known_state != arr_state:
                    self.logic_counts['O4_BLOCK_FIT'] += 1
                    is_valid = False
                    break
            if is_valid:
                filtered.append(arr)
        return filtered

    def solve(self):
        """
        执行核心求解逻辑并统计各种技巧的使用次数
        
        这是 LineSolver 的主求解方法，它：
        1. 生成所有可能的合法排列
        2. 根据已知状态过滤无效排列
        3. 对所有剩余排列求交集，找出确定的格子
        4. 统计使用了哪些解题技巧（O1, O2, O4）
        
        解题技巧识别：
        - O1 (强制填色): 当交集确定某个格子为填充时
        - O2 (强制留白): 当交集确定某个格子为空白时  
        - O4 (块匹配): 当通过已知状态排除无效排列时
        
        Returns:
            tuple: (新行状态, 新确定格子数, 技巧计数, 是否发现矛盾)
        """
        # 步骤1：生成所有可能的合法排列
        self._generate_arrangements(0, 0, [])

        # 检查是否生成了任何合法排列（如果没有，说明存在矛盾）
        if not self.possible_arrangements:
            self.contradiction_found = True
            return self.new_line, 0, self.logic_counts, True

        # 步骤2：根据已知状态过滤无效排列（O4技巧）
        filtered_arrangements = self._filter_arrangements_by_known_cells()

        # 检查过滤后是否还有合法排列
        if not filtered_arrangements:
            self.contradiction_found = True
            return self.new_line, 0, self.logic_counts, True

        # 步骤3：对所有剩余排列求交集，找出确定的格子
        # 交集初始化为第一个排列
        intersection = filtered_arrangements[0][:]

        # 与其他所有排列求交集
        for i in range(1, len(filtered_arrangements)):
            arrangement = filtered_arrangements[i]
            for j in range(self.length):
                # 如果某个位置在不同排列中状态不同，则该位置不确定
                if intersection[j] != arrangement[j]:
                    intersection[j] = UNKNOWN

        # 步骤4：更新新确定的格子并统计技巧使用
        newly_determined_cells = 0
        for i in range(self.length):
            current_state = self.new_line[i]
            intersection_state = intersection[i]

            # 如果当前是未知，但交集给出了确定状态
            if current_state == UNKNOWN and intersection_state != UNKNOWN:
                self.new_line[i] = intersection_state
                newly_determined_cells += 1

                # 根据确定的状态类型统计技巧使用
                if intersection_state == FILLED:
                    # 强制填色 - 原 O1
                    self.logic_counts['O_BASIC'] += 1
                elif intersection_state == EMPTY:
                    # 强制留白 - 原 O2
                    self.logic_counts['O_BASIC'] += 1

        return self.new_line, newly_determined_cells, self.logic_counts, self.contradiction_found


# ====================================================================
# 3. NonogramSolver 类 - 完整的谜题求解器
# ====================================================================
# 
# NonogramSolver 是整个谜题的主求解器，它：
# 1. 管理整个网格状态
# 2. 协调行列求解
# 3. 实现完整的解题流程（确定性推理 + 回溯）
# 4. 追踪难度并计算评分
# 5. 可视化显示结果

class NonogramSolver:
    """
    Nonogram 求解器，同时追踪并计算难度评分 (TDS)。
    
    主要功能：
    - 管理 R×C 的网格状态
    - 实现确定性推理（O1-O5）
    - 实现回溯算法（O6）
    - 追踪各种技巧的使用次数
    - 计算总难度评分 (TDS)
    - 可视化显示解题结果
    
    属性说明：
    - R, C: 网格的行数和列数
    - row_hints, col_hints: 行和列的提示
    - grid: 当前网格状态矩阵
    - difficulty_counts: 各种技巧的使用计数
    - solved: 是否已解决
    - contradiction: 是否发现矛盾
    """

    def __init__(self, row_hints, col_hints):
        """
        初始化 NonogramSolver
        
        Args:
            row_hints: 列表的列表，每行的提示（连续块长度）
            col_hints: 列表的列表，每列的提示（连续块长度）
            
        示例：
            row_hints = [[2, 1], [3]]  # 第1行：2个块（长度2和1），第2行：1个块（长度3）
            col_hints = [[1], [2], [1]]  # 每列1个块，长度分别为1, 2, 1
        """
        # 基本维度信息
        self.R = len(row_hints)      # 行数
        self.C = len(col_hints)      # 列数
        self.row_hints = row_hints   # 行提示
        self.col_hints = col_hints   # 列提示
        
        # 初始化网格：所有格子都是未知状态
        self.grid = np.full((self.R, self.C), UNKNOWN, dtype=int)

        # 初始化难度计数：显式列出会被代码使用到的技巧计数，避免因移除权值键导致 KeyError
        self.difficulty_counts = {
            'O_BASIC': 0,
            'O4_BLOCK_FIT': 0,
            'O5_CROSS_HATCH': 0,
            'O6_BACKTRACK': 0,
            'TOTAL_ARRANGEMENTS_PRODUCT': 0,
            'INITIAL_ARRANGEMENTS_LOG2': 0
        }

        # 新增：动态权重，用于在确定性推理每轮逐步提升技巧权重
        # 这样在多轮确定性推理中，后续轮次的推理被视为“更难”一些
        self.dynamic_weights = WEIGHTS.copy()
        # 每轮权重增加比例（例如 0.10 表示每轮增长 10%）
        self.weight_increment = 0.10

        # 求解状态标记
        self.solved = False        # 是否已完全解决
        self.contradiction = False # 是否发现矛盾

    # --- 核心辅助函数 (保持不变) ---
    def is_solved(self):
        return np.all(self.grid != UNKNOWN) and not self.contradiction

    def get_line(self, is_row, index):
        if is_row:
            return self.grid[index, :]
        else:
            return self.grid[:, index]

    def set_line(self, is_row, index, new_line):
        if is_row:
            self.grid[index, :] = new_line
        else:
            self.grid[:, index] = new_line
    
    def clone(self):
        """创建一个当前求解器的完全副本，用于假设测试。"""
        new_solver = NonogramSolver(self.row_hints, self.col_hints)
        new_solver.grid = self.grid.copy()
        new_solver.difficulty_counts = self.difficulty_counts.copy()
        new_solver.solved = self.solved
        new_solver.contradiction = self.contradiction
        return new_solver

    # --- 新增：输出解题结果的方法 ---
    def print_solution(self):
        """
        以字符形式打印出已解的 Nonogram 谜题。
        
        显示格式：
        - 填充的格子用 '█' 表示（黑色方块）
        - 留白的格子用 '.' 表示（白色方块）
        - 未知的格子用 '?' 表示（还未确定）
        
        同时显示每行的提示信息，形成完整的谜题展示。
        
        示例输出：
        --- 最终解题结果 ---
          | █ . █ 
        2 | █ █ . 
        1 | . . █ 
        -----------
        """
        print("\n--- 最终解题结果 ---")
        
        # 处理特殊情况：发现矛盾
        if self.contradiction:
            print("❌ 谜题在求解过程中发现矛盾，无法解出。")
            return

        # 处理部分求解的情况
        if not self.is_solved():
            print("⚠️ 谜题未完全解出，可能需要更深层次的逻辑或存在多个解。")

        # 计算列提示的最大长度（用于对齐）
        max_col_hints = max(len(h) for h in self.col_hints) if self.C > 0 else 0

        # 打印顶部留白（为列提示预留空间）
        print(" " * (self.C * 3 + 1))

        # 逐行打印网格和提示
        for r in range(self.R):
            # 构建行提示字符串
            row_hint_str = " ".join(map(str, self.row_hints[r]))

            # 打印行提示（右对齐）
            print(f"{row_hint_str.rjust(self.C * 2)} | ", end="")

            # 打印该行的格子状态
            for c in range(self.C):
                val = self.grid[r, c]
                if val == FILLED:
                    print("█ ", end="")  # 填充格
                elif val == EMPTY:
                    print(". ", end="")  # 空白格
                else:  # UNKNOWN
                    print("? ", end="")  # 未知格
            print()  # 换行

        # 打印底部分隔线
        print("-" * (self.C * 2 + 3 + self.C * 2))

    # --- 逻辑操作实现（O1 ~ O6）---

    def solve_line_deterministic(self, is_row, index):
        """
        应用 LineSolver 求解单行或单列，并追踪技巧使用计数（O1-O4）
        
        这个方法使用 LineSolver 来求解单个行或列，
        并统计使用了哪些基础解题技巧（O1-O4）。
        
        Args:
            is_row: bool，True表示处理行，False表示处理列
            index: int，要处理的行号或列号
            
        Returns:
            tuple: (是否有进展, 新确定的格子数)
            
        技巧统计：
        - O1_OVERLAP: 强制填色技巧使用次数
        - O2_EXCLUSION: 强制留白技巧使用次数  
        - O4_BLOCK_FIT: 块匹配技巧使用次数
        """
        original_line = self.get_line(is_row, index)
        hints = self.row_hints[index] if is_row else self.col_hints[index]

        solver = LineSolver(original_line, hints)
        new_line_list, newly_determined_cells, logic_counts, contradiction = solver.solve()
        new_line = np.array(new_line_list)

        if contradiction:
            self.contradiction = True
            return False, 0

        if newly_determined_cells > 0:
            # 将 LineSolver 返回的合并计数累加到统一计数
            self.difficulty_counts['O_BASIC'] += logic_counts.get('O_BASIC', 0)
            self.difficulty_counts['O4_BLOCK_FIT'] += newly_determined_cells

            self.set_line(is_row, index, new_line)
            return True, newly_determined_cells

        return False, 0

    def _deterministic_pass(self):
        """
        执行所有行和列的确定性推理，直到没有新的格子被确定（O1-O5综合）
        
        这是确定性推理的核心循环，它：
        1. 反复处理所有行和列
        2. 使用 LineSolver 找出确定的格子
        3. 统计各种技巧的使用（O1-O5）
        4. 直到无法确定更多格子为止
        
        Returns:
            tuple: (本次确定性传递中新确定的格子总数, 本次传递执行的轮数)
        """
        total_changes = 0
        round_count = 0
        # 确保用于累计确定性权重贡献的计数键存在
        self.difficulty_counts.setdefault('DETERMINISTIC_SCORE', 0)

        while True:
            round_count += 1
            changes_in_iteration = 0

            for r in range(self.R):
                progress, num_changes = self.solve_line_deterministic(is_row=True, index=r)
                if progress:
                    self.difficulty_counts['O5_CROSS_HATCH'] += num_changes
                    changes_in_iteration += num_changes

            for c in range(self.C):
                progress, num_changes = self.solve_line_deterministic(is_row=False, index=c)
                if progress:
                    self.difficulty_counts['O5_CROSS_HATCH'] += num_changes
                    changes_in_iteration += num_changes

            # 计算本轮的权重（使用 O_BASIC 的当前动态权重），并计算本轮贡献
            weight = self.dynamic_weights.get('O_BASIC', WEIGHTS.get('O_BASIC', 1))
            contribution = changes_in_iteration * weight
            # 累加到 difficulty_counts，便于后续评分汇总
            self.difficulty_counts['DETERMINISTIC_SCORE'] += contribution

            # 打印本轮详情：确定数、权重、本轮贡献以及累计贡献
            print(f"[确定性轮 {round_count}] 本轮确定格子数: {changes_in_iteration}, 权重: {weight:.3f}, 本轮贡献: {contribution:.3f}")
            print(f"[累计确定性贡献] {self.difficulty_counts['DETERMINISTIC_SCORE']:.3f}")
            print("[轮内计数]", {op: cnt for op, cnt in self.difficulty_counts.items()})
            print("[轮内权重]", {k: round(v, 3) for k, v in self.dynamic_weights.items()})

            if changes_in_iteration == 0:
                break

            # 若本轮有进展，则累加并提升主要技巧（O_BASIC）的动态权重
            total_changes += changes_in_iteration
            for key in ['O_BASIC']:
                if key in self.dynamic_weights:
                    self.dynamic_weights[key] = self.dynamic_weights.get(key, WEIGHTS.get(key, 1)) * (1.0 + self.weight_increment)

        return total_changes, round_count

    def calculate_tds(self):
        """
        计算总难度评分 (Total Difficulty Score, TDS)
        
        TDS 计算公式：
        TDS = 逻辑推理复杂度 + 尺寸复杂度
           = Σ(Wk × Ck) + (W_size × N × M)
        
        其中：
        - Wk: 技巧k的权值（来自 WEIGHTS 字典）
        - Ck: 技巧k的使用次数
        - N×M: 网格的总格子数
        - W_size: 尺寸惩罚因子
        
        难度等级参考：
        - TDS < 50: 简单谜题（主要靠O1-O3解决）
        - 50 ≤ TDS < 150: 中等谜题（需要O4-O5）
        - TDS ≥ 150: 困难谜题（需要O6回溯）
        
        Returns:
            float: 总难度评分
        """
        logical_complexity = 0
        for op, count in self.difficulty_counts.items():
            # 仅计入以 'O' 开头的逻辑技巧，以及初始排列和确定性轮贡献这两个统计项
            if not ( op in ('INITIAL_ARRANGEMENTS_LOG2', 'DETERMINISTIC_SCORE','LOG2_TOTAL_ARRANGEMENTS')):
                continue
            # 使用动态权重（若存在），否则回退到全局 WEIGHTS，若仍无定义则用默认权重1
            weight = self.dynamic_weights.get(op, WEIGHTS.get(op, 1))
            logical_complexity += weight * count

        size_complexity = self.dynamic_weights.get('W_SIZE', WEIGHTS.get('W_SIZE')) * (self.R * self.C)

        tds = logical_complexity + size_complexity

        


        print("\n--- 难度分析结果 ---")
        print(f"网格尺寸: {self.R}x{self.C}")
        print("操作计数 (C_k):")
        for op, count in self.difficulty_counts.items():
            # 使用动态权重或全局权重的安全获取，以避免某些权值在 WEIGHTS 中被移除时发生 KeyError
            op_weight = self.dynamic_weights.get(op, WEIGHTS.get(op, 1))
            print(f"  {op}: {count} 次 (权值: {op_weight})")

        print(f"\n逻辑推理复杂度 (∑ Wk*Ck): {logical_complexity:.2f}")
        print(f"尺寸复杂度 (W_size * N*M): {size_complexity:.2f}")
        print(f"总难度评分 (TDS): {tds:.2f}")
        print("--------------------")

        return tds

    # --- 修改 solve_and_track_difficulty 以调用 print_solution ---
    def solve_and_track_difficulty(self):
        """
        主求解循环：执行完整求解流程、追踪难度，并显示结果

        完整的求解流程：
        1. 确定性推理阶段（O1-O5）
           - 反复处理所有行和列
           - 使用交叉验证技巧
           - 直到无法确定更多格子

        2. 回溯推理阶段（O6）
           - 当确定性推理停止时启动
           - 对未知格子进行假设验证
           - 需要时进行回溯

        3. 结果展示阶段
           - 显示解题结果（成功/失败/部分解决）
           - 计算并显示难度分析

        整个流程体现了从简单到复杂的解题策略，
        优先使用简单技巧，必要时才使用复杂技巧。

        Returns:
            float: 总难度评分 (TDS)
        """

        # 阶段1：确定性推理循环（O1-O5技巧）
        max_iterations = 1000  # 防止无限循环的安全限制
        iteration = 0
        
        # 只要还没解决，就继续推理
        # 预计算：求解开始前统计每行每列的合法排列乘积及 log2，并保存
        row_product_init = 1
        print("--- 初始排列统计（开始求解之前） ---")
        for r in range(self.R):
            original_line = self.get_line(is_row=True, index=r)
            hints = self.row_hints[r]
            solver = LineSolver(original_line, hints)
            solver._generate_arrangements(0, 0, [])
            num_arrangements = len(solver.possible_arrangements)
            print(f"  初始 行 {r}: {num_arrangements} 种合法排列")
            if num_arrangements > 0:
                row_product_init *= num_arrangements

        col_product_init = 1
        for c in range(self.C):
            original_col = self.get_line(is_row=False, index=c)
            hints = self.col_hints[c]
            solver = LineSolver(original_col, hints)
            solver._generate_arrangements(0, 0, [])
            num_arrangements = len(solver.possible_arrangements)
            print(f"  初始 列 {c}: {num_arrangements} 种合法排列")
            if num_arrangements > 0:
                col_product_init *= num_arrangements

        combined_init = row_product_init * col_product_init
        initial_log2 = math.log2(combined_init) if combined_init > 0 else 0
        self.initial_arrangements_log2 = initial_log2
        # 将初始 log2 放入 difficulty_counts 以便展示
        self.difficulty_counts['INITIAL_ARRANGEMENTS_LOG2'] = initial_log2
        print(f"初始 行乘积: {row_product_init}, 初始 列乘积: {col_product_init}, 初始总乘积: {combined_init}")
        print(f"初始排列信息 log2: {initial_log2:.3f}")

        while not self.is_solved() and not self.contradiction and iteration < max_iterations:
            iteration += 1
            # 执行一轮确定性推理，返回本轮新确定格子总数及确定性内部轮次数
            changes_this_iteration, rounds = self._deterministic_pass()
            progress_made = changes_this_iteration > 0

            # 每轮输出：本轮新增确定格子数、当前操作计数快照与动态权重
            print(f"[迭代 {iteration}] 本轮确定格子数: {changes_this_iteration} (确定性内部轮数: {rounds})")
            # 打印操作计数（简洁格式）
            print("[计数]", {op: cnt for op, cnt in self.difficulty_counts.items()})
            # 打印权重（取小数点后三位以免过长）
            print("[权重]", {k: round(v, 3) for k, v in self.dynamic_weights.items()})

            # 如果本轮无进展，则统计每行每列的合法排列数量...
            if not progress_made:
                print(f"确定性推理停止在第 {iteration} 轮，无法继续进展。")
                print("正在统计每行每列的合法排列数量...")
                
                # 统计行的合法排列数量
                row_arrangements_product = 1
                for r in range(self.R):
                    original_line = self.get_line(is_row=True, index=r)
                    hints = self.row_hints[r]
                    solver = LineSolver(original_line, hints)
                    solver._generate_arrangements(0, 0, [])
                    num_arrangements = len(solver.possible_arrangements)
                    print(f"  行 {r}: {num_arrangements} 种合法排列")
                    if num_arrangements > 0:
                        row_arrangements_product *= num_arrangements
                
                # 统计列的合法排列数量
                col_arrangements_product = 1
                for c in range(self.C):
                    original_line = self.get_line(is_row=False, index=c)
                    hints = self.col_hints[c]
                    solver = LineSolver(original_line, hints)
                    solver._generate_arrangements(0, 0, [])
                    num_arrangements = len(solver.possible_arrangements)
                    print(f"  列 {c}: {num_arrangements} 种合法排列")
                    if num_arrangements > 0:
                        col_arrangements_product *= num_arrangements
                
                # 计算行列排列数量的乘积并取 log2
                total_arrangements_product = row_arrangements_product * col_arrangements_product
                log2_total_arrangements = math.log2(total_arrangements_product) if total_arrangements_product > 0 else 0
                
                print(f"行排列乘积: {row_arrangements_product}")
                print(f"列排列乘积: {col_arrangements_product}")
                print(f"总排列乘积: {total_arrangements_product}")
                print(f"log2(总排列乘积): {log2_total_arrangements}")
                
                # 将 log2 值存入难度计数，用于后续难度评分
                self.difficulty_counts['LOG2_TOTAL_ARRANGEMENTS'] = log2_total_arrangements
                break

        # 阶段2：打印解题结果
        self.print_solution()

        # 阶段3：计算并返回最终难度评分
        return self.calculate_tds()


# ====================================================================
# 4. 示例运行和测试
# ====================================================================
# 
# 这部分提供了两个测试案例，展示求解器在不同难度谜题上的表现：
# 
# 1. 简单谜题（5x5 T字形）：
#    - 预期主要通过 O1, O2, O5 解决
#    - O6 回溯计数应该为 0
#    - TDS 应该较低（< 50）
# 
# 2. 复杂谜题（25x25）：
#    - 预期需要更复杂的推理
#    - 可能需要 O6 回溯技巧
#    - TDS 应该较高（> 100）
# 
# 通过对比可以观察到不同难度谜题的技巧使用模式和难度评分差异。

if __name__ == '__main__':
    # ====================================================================
    # 测试案例1：简单谜题（5x5 T字形图案）
    # ====================================================================
    # 这个简单的5x5谜题形成一个T字形图案
    # 行提示：[5]表示整行都是填充，[1]表示一个长度为1的块
    # 列提示：[1,1,5,1,1]表示中间列全填充，其他列各有一个填充格
    # 
    # 预期结果：
    # █████
    # .█...
    # .█...
    # .█...
    # .█...
    
    print("=== 测试案例1：简单谜题 (5x5 T字形) ===")
    print("预期：主要通过 O1, O2, O5 解决，O6 计数为 0，TDS < 50")
    
    easy_row_hints = [[5], [1], [1], [1], [1]]    # 行提示
    easy_col_hints = [[1], [1], [5], [1], [1]]    # 列提示

    solver_easy = NonogramSolver(easy_row_hints, easy_col_hints)
    tds_easy = solver_easy.solve_and_track_difficulty()
    
    print(f"简单谜题 TDS: {tds_easy:.2f}")

    print("\n" + "=" * 60 + "\n")

    # 示例谜题：一个需要少量回溯的 5x5 谜题
    # 提示：行 [1, 1], [3], [5], [3], [1] ; 列 [1], [3], [5], [3], [1]
    hard_row_hints = [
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
    hard_col_hints = [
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
    hard_row_hints =[[3, 3], [1, 1], [1, 2, 1], [2, 1, 2], [1, 1], [3, 1], [5], [1, 1, 1, 1], [1, 1], [2, 2], [1, 1], [1, 2, 1], [3, 3], [1, 1], [5]]
    hard_col_hints =[[1, 1], [3, 1], [1, 1], [1, 2, 1], [2, 1, 2], [3], [1, 1, 1], [5], [1, 1, 1], [3], [2, 1, 2], [1, 2, 1], [1, 1],
     [3, 1], [1, 1]]
    hard_row_hints = [[6], [1, 1], [1, 1, 1], [6, 1, 1], [1, 1], [1, 7], [4, 2], [1, 3, 3], [1, 1, 1, 1, 1], [4, 1, 2, 3], [1, 1], [1, 3, 2], [3, 2, 1, 1], [1,  1, 1, 1], [5, 4]]
    hard_col_hints = [[4, 1], [1, 1, 1], [1, 1, 1],[1, 4, 3], [1, 1, 1],  [4, 6, 1], [1, 1, 1], [1, 3, 3], [1, 4, 4], [1, 1, 1], [4, 5, 4], [3, 1, 1], [1, 3, 1], [1, 4], [1, 1]]
    # hard_row_hints = [[4, 2, 1], [4, 2, 1], [2, 3], [8, 1], [2, 3, 5], [3, 2, 3, 1], [3, 3, 2, 1], [7, 1, 1], [2, 3, 4], [1, 4, 5], [1, 4, 4], [3, 4], [1, 3], [1, 3], [1, 4]]
    # hard_col_hints = [[11], [9], [2, 1, 3], [2, 1, 1], [1, 2,  3], [9],[ 13], [5,3], [3, 1], [ 2, 2], [3, 1, 2], [9, 2], [2, 1, 5], [ 9], [5]]
    # hard_row_hints = [[15], [1, 1], [1, 1,1, 1], [1, 1,1, 1], [1, 1,1, 1], [1, 1], [15], [3, 3], [1, 3, 1], [1, 1,1, 1], [1, 1], [1, 1], [3, 3], [1, 1], [7]]
    # hard_col_hints = [[7], [1, 1], [1, 3, 1], [1, 6], [1, 2, 3], [1,2,1, 1], [1,1,2,1,1], [1,1,1,1], [1,1,2,1,1], [1,2,1, 1], [1, 2, 3], [1, 6], [1, 3,1], [1, 1], [7]]
    # hard_row_hints = [[1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1,1], [2], [2], [1 ,1], [1, 1], [1, 1], [1, 1], [1, 1], [1,1]]
    # hard_col_hints = [[1], [1], [1], [1], [1], [1], [1], [15], [1], [1], [1], [1], [1], [1], [1]]

    print("=== 运行较难谜题 (5x5) ===")
    solver_hard = NonogramSolver(hard_row_hints, hard_col_hints)
    solver_hard.solve_and_track_difficulty()