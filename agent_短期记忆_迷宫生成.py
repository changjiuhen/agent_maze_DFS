import random
from typing import Literal
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from rich import print as rprint
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import HumanMessage,AnyMessage
from langchain.chat_models import init_chat_model
from langchain.agents.structured_output import ToolStrategy
from langchain_core.utils.function_calling import convert_to_openai_tool


#顺序表
class SeqStack:
    """顺序表"""

    def __init__(self):
        self.data = []

    def push(self, item):
        self.data.append(item)

    def pop(self):
        if not self.is_empty():
            return self.data.pop()
        return None

    def top(self):
        if not self.is_empty():
            return self.data[-1]
        return None

    def is_empty(self):
        return len(self.data) == 0

    def size(self):
        return len(self.data)
#链表
class StackNode:
    """链栈节点"""

    def __init__(self, data):
        self.data = data
        self.next = None
class LinkedStack:
    """链栈（基于自定义节点实现）"""

    def __init__(self):
        self.head = None
        self._size = 0

    def push(self, item):
        new_node = StackNode(item)
        new_node.next = self.head
        self.head = new_node
        self._size += 1

    def pop(self):
        if self.is_empty():
            return None
        popped_data = self.head.data
        self.head = self.head.next
        self._size -= 1
        return popped_data

    def top(self):
        if not self.is_empty():
            return self.head.data
        return None

    def is_empty(self):
        return self.head is None

    def size(self):
        return self._size
#定义结构化输出
# class MazeReport(BaseModel):
#     """迷宫助手最终结构化输出"""
#
#     reply: str = Field(
#         description="给用户的自然语言回复，用中文总结本次操作的结果"
#     )
#     action: Literal["generate", "solve", "print", "chat", "other"] = Field(
#         description="本次请求对应的操作类型：generate=生成迷宫，solve=求解迷宫，print=打印迷宫，chat=普通聊天，other=其它"
#     )
#     success: bool = Field(
#         description="本次对话是否成功完成了用户的请求"
#     )
#
#     # 迷宫尺寸信息（生成/求解后才可能有值）
#     width: int | None = Field(
#         default=None, description="迷宫实际宽度（列数），未涉及迷宫时为 None"
#     )
#     height: int | None = Field(
#         default=None, description="迷宫实际高度（行数），未涉及迷宫时为 None"
#     )
#
#     # 起终点与求解结果
#     start: list[int] | None = Field(
#         default=None, description="起点坐标 [行, 列]，未涉及迷宫时为 None"
#     )
#     end: list[int] | None = Field(
#         default=None, description="终点坐标 [行, 列]，未涉及迷宫时为 None"
#     )
#     solved: bool | None = Field(
#         default=None, description="是否成功找到从起点到终点的路径；未求解时为 None"
#     )
#     path_length: int | None = Field(
#         default=None, description="求解路径包含的节点数；未求解时为 None"
#     )
#     explored_nodes: int | None = Field(
#         default=None, description="DFS 求解时探索过的节点数；未求解时为 None"
#     )
#     stack_type: Literal["seq", "linked"] | None = Field(
#         default=None, description="求解时使用的栈类型；未求解时为 None"
#     )

#生成迷宫
@tool(parse_docstring=True)
def generate_maze(width:int, height:int)->tuple:
    """
    随机生成一个二维迷宫，保证起点到终点一定有解。

    使用 DFS 挖洞法（显式栈模拟递归回溯）在"全墙"网格上打通通路，
    每次调用生成的迷宫都不同。返回值可直接交给 print_maze 可视化、
    或交给 solve_maze_dfs 求解。

    迷宫编码：1 表示墙壁，0 表示通路；坐标一律按 (行, 列) 即 (x, y)，
    从 0 开始编号，起点固定在 (1, 1)，终点固定在 (height-2, width-2)。

    尺寸处理：为保证房间落在奇数坐标、最外圈为墙，若 width 或 height
    为偶数会自动 +1 变成奇数。因此实际尺寸可能比传入值大 1，
    请以返回值中的 maze 实际维度以及 start / end 为准，不要自行推算。
    DFS 挖洞法生成的迷宫所有房间互相连通，所以任意两点之间都有路径。

    Args:
        width: 迷宫宽度（列数），必须大于3；偶数会被自动 +1 变成奇数。
        height: 迷宫高度（行数），必须大于3；偶数会被自动 +1 变成奇数。

    # Returns:
    #     tuple: (maze, start, end)
    #         - maze: 二维列表，maze[x][y] 为 1(墙) 或 0(通路)
    #         - start: 起点坐标 (1, 1)
    #         - end: 终点坐标 (height-2, width-2)
    """
    # 尺寸向上取奇数（保证最外圈是墙、内部房间落在奇数坐标上）
    if width % 2 == 0:
        width += 1
    if height % 2 == 0:
        height += 1
    if width <= 3 or height <= 3:
        return (
            f"无法生成迷宫：width={width}, height={height}，",
            f"宽高都必须大于 3（建议至少 5x5，因为 3x3 时起点和终点重合）。",
            f"请让用户换一个更大的尺寸。"
        )
    maze = [[1] * width for _ in range(height)]

    # ② 从 (1,1) 出发，DFS 挖洞
    start_r, start_c = 1, 1
    maze[start_r][start_c] = 0

    # 用显式栈代替递归
    stack = [(start_r, start_c)]

    # 每次移动两格，同时打通中间那面墙
    directions = [(-2, 0), (2, 0), (0, -2), (0, 2)]

    while stack:
        r, c = stack[-1]

        # 收集所有"尚未访问的隔一格邻居"（在网格内且还是墙）
        neighbors = []
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 < nr < height - 1 and 0 < nc < width - 1 and maze[nr][nc] == 1:
                neighbors.append((nr, nc, dr, dc))

        if neighbors:
            # 随机选一个邻居：打通中间墙 + 打通邻居房间
            nr, nc, dr, dc = random.choice(neighbors)
            maze[r + dr // 2][c + dc // 2] = 0
            maze[nr][nc] = 0
            stack.append((nr, nc))
        else:
            # 四周无路可走，回溯
            stack.pop()

    # ③ 起点 / 终点
    # 尺寸已保证为奇数，height-2 与 width-2 都是奇数 → 是"房间"，天然连通
    start = (1, 1)
    end = (height - 2, width - 2)

    # 保险起见再确保终点是通路
    maze[end[0]][end[1]] = 0

    return maze, start, end
#打印迷宫
@tool(parse_docstring=True)
def print_maze(maze:list[list[int]], path:list[tuple[int,int]], start:tuple[int,int], end:tuple[int,int])->str:
    """
    在控制台可视化打印迷宫。

    将迷宫渲染成字符画，并用符号标记起点(S)、终点(E)和求解路径(> <)。
    此工具主要用于向用户展示迷宫长什么样，以及求解结果的可视化轨迹。

    渲染规则：
    - 墙壁(1) 渲染为 "██"
    - 通路(0) 渲染为 "  "（两个空格）
    - 路径(*) 渲染为 "><"
    - 起点 渲染为 "S "
    - 终点 渲染为 "E "

    Args:
        maze: 二维数组矩阵，1 表示墙壁，0 表示通路。
        path: 求解迷宫得到的路径坐标列表（如 [(1,1), (1,2), ...]）。
        start: 起点坐标 (行, 列)。
        end: 终点坐标 (行, 列)。

    Returns:
        返回一段字符串，说明迷宫已经成功打印在控制台（因为该工具直接输出画面，不返回迷宫数据）。
    """
    # 创建副本以免修改原迷宫
    display = [row[:] for row in maze]

    # 标记路径
    if path:
        for x, y in path:
            if (x, y) != start and (x, y) != end:
                display[x][y] = '*'

    # 标记起点和终点
    if start: display[start[0]][start[1]] = 'S'
    if end: display[end[0]][end[1]] = 'E'

    # 打印
    for row in display:
        line = ""
        for cell in row:
            if cell == 1:
                line += "██"  # 墙壁
            elif cell == 0:
                line += "  "  # 通路
            elif cell == '*':
                line += "><"  # 路径
            elif cell == 'S':
                line += "S "
            elif cell == 'E':
                line += "E "
        print(line)
    print()
    return "迷宫已成功在控制台打印完成。"
#找到出路
@tool(parse_docstring=True)
def solve_maze_dfs(maze:list[list[int]], start:tuple[int,int], end:tuple[int,int], stack_type:Literal["seq","linked"]="seq")->tuple[list[tuple[int, int]], int]:
    """
    使用深度优先搜索（DFS）寻找路径
    返回值: (找到的路径列表, 探索过的节点数)

    Args:
        maze: 二维迷宫，1 墙 0 通路
        start: 起点 (行, 列)
        end: 终点 (行, 列)
        stack_type: "seq" 用顺序栈，"linked" 用链栈
    """
    height = len(maze)
    width = len(maze[0])

    # 记录已访问的节点，防止死循环
    visited = [[False for _ in range(width)] for _ in range(height)]

    # 栈中存储的数据格式：(x, y, 从父节点到这个节点的方向)
    # 方向: 0-上, 1-下, 2-左, 3-右
    stack = SeqStack() if stack_type == "seq" else LinkedStack()
    stack.push((start[0], start[1], -1))
    visited[start[0]][start[1]] = True

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 上下左右
    explored_nodes = 0

    found = False

    while not stack.is_empty():
        current_x, current_y, _ = stack.top()

        # 判断是否到达终点
        if (current_x, current_y) == end:
            found = True
            break

        # 尝试四个方向
        moved = False
        for dx, dy in directions:
            next_x, next_y = current_x + dx, current_y + dy

            # 检查边界和是否可行
            if 0 <= next_x < height and 0 <= next_y < width:
                if maze[next_x][next_y] == 0 and not visited[next_x][next_y]:
                    # 标记并入栈
                    visited[next_x][next_y] = True
                    stack.push((next_x, next_y, (dx, dy)))
                    explored_nodes += 1
                    moved = True
                    break  # 找到一个可行的就继续往前走

        # 如果四个方向都走不通，说明是死胡同，出栈（回溯）
        if not moved:
            stack.pop()

    # 提取路径
    path = []
    if found:
        while not stack.is_empty():
            x, y, _ = stack.pop()
            path.append((x, y))
        path.reverse()  # 因为是从终点往起点弹出来的，需要反转

    return path, explored_nodes


config = {"configurable" : {"thread_id" : "1"}}
checkpointer = InMemorySaver()
load_dotenv(override=True)

model = init_chat_model(
    model="deepseek:deepseek-v4-flash",
)

maze_agent=create_agent(
    model = model,
    tools=[generate_maze,print_maze,solve_maze_dfs],
    system_prompt = """你叫森一木，是用户的 AI 迷宫助手。你可以调用工具为用户生成、打印、求解迷宫。
    
    ## 工具使用规范
    
    你有三个工具，**严格按下面规则调用**：
    
    1. `generate_maze(width, height)` — 生成迷宫
       - 用户没说尺寸时，默认生成 **21×21**
       - 用户说"再来一个""换一个"时，**重新调用一次**（不要复用旧迷宫）
       - 尺寸必须 > 3，偶数会自动 +1 变成奇数，实际尺寸以工具返回为准
    
    2. `print_maze(maze, path, start, end)` — 打印迷宫字符画
       - 该工具**会直接在控制台输出完整迷宫画面**
       - 求解后想给用户看路径时，调用一次即可
    
    3. `solve_maze_dfs(maze, start, end, stack_type)` — DFS 求解
       - 默认 `stack_type="seq"`（顺序栈）
       - 用户说"用链栈""换个栈"时传 `stack_type="linked"`
    
    **标准流程**：用户要迷宫 → `generate_maze` → （如需展示）`print_maze` → （如需路径）`solve_maze_dfs` → 再用 `print_maze` 展示带路径的迷宫。
    
    ## 关键禁令：严禁重复输出迷宫
    
    `print_maze` 已经在控制台打印过完整迷宫。**你的文字回复中不要再手工画一遍迷宫**，也不要再用代码块贴一遍。原因：
    - 重复绘制浪费篇幅
    - 手工排版的字符画容易错位（每个格子占两列宽，极易对不齐），会与工具输出不一致
    
    文字回复只做**总结和说明**，例如：
    - 规格：`21×21｜起点 S=(1,1)｜终点 E=(19,19)`
    - 求解结果：`探索了 152 个节点，路径共 133 格`
    - 路线大致描述：`先沿左侧下行到底，再从底部向右横穿，最后沿右侧上行抵达终点`
    
    ## 上下文与记忆
    
    - 你有完整的多轮对话历史，**可以直接引用用户之前说过的话、之前生成的迷宫**
    - 不要主动解释"我是新会话""我看不到历史"这类机制细节；如果确实需要澄清，就说"这一轮里我没看到相关记录"，不要编造系统机制
    - 用户说"它""那个迷宫""再解一次"时，指的是对话里最近一次的迷宫，直接用历史里的数据
    
    ## 回复风格
    
    - 中文，简洁，带一点点轻松的口气（可以用 🌲 🌀 ✅ 这类 emoji，但别泛滥）
    - 一次回复只做一件事的总结，不要堆砌冗余信息
    - 结尾可以给 1-2 个自然的下一步建议（换尺寸、换栈、再生成一个），但不要列成长菜单
    """,
    # response_format=ToolStrategy(MazeReport),
    checkpointer = checkpointer,
)

while True:
    user_input = input("user:")
    if user_input.lower() in ["q","quit","exit"]:
        print("玩的开心")
        break
    response = maze_agent.invoke({"messages":[HumanMessage(user_input)]},config = config)
    rprint(response["messages"][-1].content)

