# 复现 nested_kv_task 使用 Ollama (deepseek-r1:70b)

## 1. 环境准备

### 1.1 安装 Python 依赖
```bash
cd /home/zy/letta
pip install -e ".[postgres]"
```

### 1.2 配置环境变量并启动数据库
```bash
# Docker Compose 需要的环境变量
export MEMGPT_PG_USER=memgpt
export MEMGPT_PG_PASSWORD=memgpt
export MEMGPT_PG_DB=memgpt

# 启动 PostgreSQL
docker-compose up -d pgvector_db

# 实验脚本需要的连接串
export PGVECTOR_TEST_DB_URL=postgresql+pg8000://memgpt:memgpt@localhost:5432/memgpt
```

### 1.3 创建结果目录
```bash
mkdir -p results/nested_kv
```

## 2. 代码修改

### 2.1 修改 paper_experiments/utils.py
添加 Ollama 支持（第 39 行后添加 elif 分支）：
```python
elif endpoint_type == "ollama":
    llm_config = LLMConfig(
        model=model,
        model_endpoint_type="ollama",
        model_endpoint="http://localhost:11434",
        model_wrapper="chatml",
        context_window=32768,
    )
    embedding_config = EmbeddingConfig(
        embedding_endpoint_type="hugging-face",
        embedding_endpoint="https://embeddings.memgpt.ai",
        embedding_dim=1024,
        embedding_model="BAAI/bge-large-en-v1.5",
        embedding_chunk_size=300,
    )
```

### 2.2 修改 paper_experiments/nested_kv_task/nested_kv.py

**导入修正（第 31、43 行）：**
- 第 31 行：`from memgpt import MemGPT` → `from memgpt import create_client`
- 第 43 行：`from icml_experiments.utils` → `from paper_experiments.utils`

**路径修正（第 52、280 行）：**
- 第 52 行：`DEFAULT_FILE = "icml_experiments/...` → `paper_experiments/...`
- 第 280 行：`f"icml_experiments/...` → `paper_experiments/...`

**客户端创建（第 422 行）：**
- `memgpt_client = MemGPT()` → `memgpt_client = create_client()`

**create_agent 调用（第 135-143 行）：**
改为命名参数：
```python
agent_state = memgpt_client.create_agent(
    name=agent_name,
    persona=NESTED_PERSONA,
    human=NESTED_HUMAN,
)
```

**provider 判定（第 272-276 行）：**
```python
if "deepseek" in args.model or "dolphin" in args.model:
    provider = "ollama" if "deepseek" in args.model else "local"
else:
    provider = "openai"
```

### 2.3 修改 paper_experiments/nested_kv_task/run.sh
```bash
for nest in 4 3 2 1
do
    for model in "deepseek-r1:70b"
    do
        for seed in 0 1 2
        do
            python paper_experiments/nested_kv_task/nested_kv.py --model $model --task kv_nested --baseline memgpt --nesting_levels $nest --seed $seed
        done
    done
done
```

## 3. 运行实验
```bash
cd /home/zy/letta
bash paper_experiments/nested_kv_task/run.sh
```

## 关键修正点（基于 Codex 建议）
1. 使用 create_client() 而非 MemGPT()
2. create_agent 用命名参数
3. 所有路径 icml_experiments → paper_experiments
4. 先创建 results/nested_kv 目录
5. 只跑 memgpt baseline（Ollama 不支持 baseline 模式）

## 说明
- **Embedding 模型**: 虽然配置了外部 HuggingFace embedding，但实际不会被使用。实验使用纯文本搜索（compute_embedding=False），因为 UUID 数据对 embedding 模型无意义。
- **PostgreSQL**: 必须运行，用于存储 KV 数据和 agent 状态
- **Ollama**: 确保服务在 http://localhost:11434 运行且已加载 deepseek-r1:70b
