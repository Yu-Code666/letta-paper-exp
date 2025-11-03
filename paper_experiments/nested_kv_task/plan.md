# 复现 nested_kv_task 使用 Ollama (deepseek-r1:70b)

## 1. 环境准备

### 1.1 安装 Python 依赖
```bash
cd /home/zy/letta
pip install -e ".[postgres]"
```
这将安装核心包和 PostgreSQL 支持 (pgvector, pg8000)。

### 1.2 配置环境变量
创建或配置数据库连接环境变量：
```bash
export PGVECTOR_TEST_DB_URL="postgresql+pg8000://your_user:your_password@localhost:5432/your_db"
export OPENAI_API_KEY="dummy"  # 虽然不用 OpenAI，但某些代码可能检查
```

### 1.3 启动 PostgreSQL 数据库
```bash
cd /home/zy/letta
docker-compose up -d pgvector_db
```

## 2. 代码修改

### 2.1 修改 `paper_experiments/utils.py`
需要添加对 Ollama 的支持。当前的 `get_experiment_config` 函数只支持 "openai" 和硬编码的 "local" (dolphin-2.5-mixtral)。

在第 39-54 行的 else 分支中，添加对 Ollama 的配置：
- 将 `model_endpoint_type` 改为 "ollama"
- 将 `model_endpoint` 改为 "http://localhost:11434"
- 移除 model 的断言检查
- 设置适当的 context_window (deepseek-r1:70b 支持较大的上下文)
- model_wrapper 使用 "chatml"

对于 embedding，可以使用本地的 Hugging Face 模型或者保持使用外部端点。

### 2.2 修改 `paper_experiments/nested_kv_task/nested_kv.py`
修改路径引用：
- 第 43 行：`from icml_experiments.utils` → `from paper_experiments.utils`
- 第 52 行：`DEFAULT_FILE = "icml_experiments/nested_kv_task/...` → `paper_experiments/nested_kv_task/...`
- 第 373 行：`f"icml_experiments/nested_kv_task/data/...` → `paper_experiments/nested_kv_task/data/...`

修改模型配置逻辑（第 272-276 行）：
- 当使用 deepseek-r1:70b 时，provider 应设置为 "ollama"

### 2.3 修改 `paper_experiments/nested_kv_task/run.sh`
修改循环配置：
- 将模型列表改为: `"deepseek-r1:70b"`
- 修改 Python 脚本路径：`icml_experiments/nested_kv_task/nested_kv.py` → `paper_experiments/nested_kv_task/nested_kv.py`
- baseline 循环改为只运行 "memgpt" (因为本地模型不支持 baseline 模式)
- 可以减少 seed 数量以加快测试 (例如只用 0-2)

## 3. 验证数据文件

确认以下数据文件存在：
- `paper_experiments/nested_kv_task/data/kv-retrieval-140_keys.jsonl.gz`
- `paper_experiments/nested_kv_task/data/random_orderings_100_samples_140_indices_{1,2,3,4}_levels.jsonl`

## 4. 运行实验

```bash
cd /home/zy/letta
bash paper_experiments/nested_kv_task/run.sh
```

结果将保存在 `results/nested_kv/` 目录下。

## 关键配置点

1. **Ollama 模型名称**: 使用完整名称 "deepseek-r1:70b"
2. **endpoint_type**: "ollama"
3. **endpoint**: "http://localhost:11434"
4. **model_wrapper**: "chatml" (DeepSeek 模型通常兼容 ChatML 格式)
5. **context_window**: 建议设置为 32768 或更高（如果模型支持）
6. **embedding**: 可以使用本地 Hugging Face 模型或外部端点

