main.py
├── 数据结构
│   ├── SeqStack        顺序栈
│   ├── StackNode       链栈节点
│   └── LinkedStack     链栈
├── 工具函数
│   ├── generate_maze   @tool  DFS 挖洞法生成迷宫
│   ├── print_maze      @tool  字符画可视化
│   └── solve_maze_dfs  @tool  DFS 求解
├── 结构化输出（当前注释）
│   └── MazeReport     
├── Agent 构建
│   ├── config / checkpointer / model
│   └── maze_agent      create_agent(...)
└── 交互主循环
    └── while True: input → invoke → rprint
