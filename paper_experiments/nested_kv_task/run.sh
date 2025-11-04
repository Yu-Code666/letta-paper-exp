#!/bin/bash

# 关键：设置 no_proxy 避免本地 Ollama 请求被代理拦截
export no_proxy=localhost,127.0.0.1

# Docker Compose 需要的环境变量
export MEMGPT_PG_USER=memgpt
export MEMGPT_PG_PASSWORD=memgpt
export MEMGPT_PG_DB=memgpt

# 实验脚本需要的连接串
export PGVECTOR_TEST_DB_URL=postgresql+pg8000://memgpt:memgpt@localhost:5432/memgpt

# 遍历不同的嵌套层级，从4层到1层
for nest in 4 3 2 1
do
    # 使用本地 Ollama 模型
    for model in "deepseek-r1:70b"
    do
        # 遍历不同的随机种子，用于实验的可重复性（使用较少种子加快测试）
        for seed in 0 1 2
        do
            # 运行嵌套键值对任务实验
            # --model: 指定使用的模型
            # --task: 任务类型为嵌套键值对
            # --baseline: 基线方法（只运行 memgpt，因为 Ollama 不支持 baseline 模式）
            # --nesting_levels: 嵌套层级数
            # --seed: 随机种子
            python paper_experiments/nested_kv_task/nested_kv.py --model $model --task kv_nested --baseline memgpt --nesting_levels $nest --seed $seed
        done
    done
done
