# 嵌套 KV 任务（nested_kv.py）执行流程说明

本文面向快速理解并复现实验，聚焦 `paper_experiments/nested_kv_task/nested_kv.py` 的运行路径、关键函数与输入输出。

## 实验背景与目标
- 任务来源：在合成的 KV 检索任务基础上扩展“嵌套检索”（值也可能是键，需要多跳查询）。
- 数据规模：固定 140 对 UUID（约 8k tokens）。
- 变量因素：嵌套层数从 0 到 4；每种层数采样多种键顺序与嵌套位置配置。
- 实验目标：让 MemGPT 能从“归档内存（archival memory）”中跨多条记录进行多跳查找，直到值不再是一个键。

## 目录与数据
- 默认数据文件：`paper_experiments/nested_kv_task/data/kv-retrieval-140_keys.jsonl.gz`（`DEFAULT_FILE` 定义于 `paper_experiments/nested_kv_task/nested_kv.py:46`）。
- 嵌套索引配置：`paper_experiments/nested_kv_task/data/random_orderings_100_samples_140_indices_{N}_levels.jsonl`，其中 `{N}` 为嵌套层数；脚本按 `--seed` 选择对应的索引序列。
- 结果输出目录（需预先创建）：`results/nested_kv`。

## 依赖与环境
- 主要依赖：`memgpt`、`openai`、`tqdm`、`pgvector` 后端等。
- MemGPT 实验配置来自：`paper_experiments/utils.py:23` 的 `get_experiment_config`。
- 数据库存储：通过 `PGVECTOR_TEST_DB_URL` 提供 PostgreSQL/pgvector 连接串。
- Provider 选择（`__main__` 中）：
  - 模型名包含 `deepseek` → `ollama`
  - 模型名为 `ehartford/dolphin-2.5-mixtral-8x7b` → `local`
  - 其他 → `openai`

## 命令行参数
入口在 `paper_experiments/nested_kv_task/nested_kv.py:244`：
- `--model`：使用的模型名称（如 `gpt-4-1106-preview`、`deepseek-r1:70b`）。
- `--nesting_levels`：嵌套层数（默认 1）。
- `--seed`：随机种子（用于从索引文件中选取一条配置）。
- `--task`：`kv` 或 `kv_nested`（本实验用 `kv_nested`）。
- `--kv_data`：KV 源数据文件路径（默认 `DEFAULT_FILE`）。
- `--baseline`：`memgpt` 或与 `--model` 相同的模型名（非 `memgpt` 时必须与 `--model` 一致）。
- `--rerun`：若结果文件已存在则跳过（默认 False，传参即为 True）。

示例（OpenAI + MemGPT）：
- `python paper_experiments/nested_kv_task/nested_kv.py --model gpt-4-1106-preview --task kv_nested --baseline memgpt --nesting_levels 3 --seed 0`

示例（Ollama DeepSeek + MemGPT）：
- 先确保 `results/nested_kv` 已创建，且本地 `ollama` 与 `nomic-embed-text`/`deepseek-r1:70b` 可用。
- `python paper_experiments/nested_kv_task/nested_kv.py --model deepseek-r1:70b --task kv_nested --baseline memgpt --nesting_levels 3 --seed 0`

示例（纯基线，大模型直接读 JSON）：
- `python paper_experiments/nested_kv_task/nested_kv.py --model gpt-4-1106-preview --task kv_nested --baseline gpt-4-1106-preview --nesting_levels 3 --seed 0`

## 总体执行流程
1) 解析参数与 provider 判定（`paper_experiments/nested_kv_task/nested_kv.py:262`）。
2) 结果文件存在性检查与跳过逻辑（:270）。
3) 加载 KV 源数据（仅取第一条）并构建有序字典 `OrderedDict`（:282、:289、:294）。
4) 若为 `kv_nested`：
   - 读取对应嵌套层数的索引文件（:364），按 `--seed` 选取一组索引（:368-:370）。
   - 以该索引序列将若干键的值替换为“下一个键”，构造嵌套链（`create_nested_kv_data`，:314）。
   - 选择第一个索引作为查询键（:373-:375），生成用户任务提示语（:382）。
5) 否则（`kv`）：生成普通单跳查询提示语（:395-:404）。
6) 根据 `--baseline`：
   - `memgpt`：创建 MemGPT 配置与客户端，插入数据到归档内存，运行代理（`run_nested_kv_task`，:104）。
   - 非 `memgpt`：构造含完整 JSON 的 prompt，直接调用模型（`run_baseline`，:157）。
7) 计算“标准答案”（最终值）以便评估（`get_nested_key`，:339；记录在 `query_key_value`）。
8) 输出 JSON 结果文件到 `results/nested_kv`（:431-:436）。

## 关键函数与模块
- 文本检索覆盖：`archival_memory_text_search(self, query, page=0)`（`paper_experiments/nested_kv_task/nested_kv.py:53`）
  - 背景：合成 UUID 属于语义嵌入分布外，默认的向量检索难以命中；因此用“纯文本匹配”覆盖 MemGPT 的 `archival_memory_search`。
  - 实现：调用 `self.persistence_manager.archival_memory.storage.query_text(query, limit, offset)`，分页返回，并格式化成可读字符串（包含“memory: ...”）提供给 Agent。
- KV 文件读取：`load_jsonl_to_list(filename)`（:87）
  - 读取 `.jsonl` 为列表（多行多 JSON）。
- MemGPT 路径：`run_nested_kv_task(config, memgpt_client, kv_dict, user_message)`（:104）
  - 删除同名旧 Agent（:123-:126），创建新 Agent（:128-:133）。
  - 获取运行时 Agent 对象并“猴子补丁”替换检索函数为文本检索（:135-:139）。
  - 将每条 KV 以文本形式插入归档内存（:140-:145），示例行格式：`Key-value pair: key = <K>, value = <V>`。
  - 发送用户消息给 Agent（:147-:154）；若非 OpenAI 端点，追加一条“仅返回最终答案”的追问，约束输出。
  - 返回 Agent 的响应对象。
- 直接基线：`run_baseline(model_id, query_key, kv_dict)`（:157）
  - 构造任务说明 + 完整 JSON（:169-:196），以“多跳”规则提示模型仅返回值。
  - 按 `model_id` 做模型名映射与端点设置（:203-:217）。
  - 通过 `openai.chat.completions.create` 请求（:219-:226），读取 `content` 作为答案（:236-:239）。
- 嵌套构造：`create_nested_kv_data(kv_d, nest_indices)`（:314）
  - 给定索引序列 `[i0, i1, i2, ...]`，依次把 `i0` 的值改成 `i1` 的键、`i1` 的值改成 `i2` 的键……从而把若干键串成链。
- 真值计算：`get_nested_key(original_key, kv_d)`（:339）
  - 从 `original_key` 开始做 while 循环：只要当前值仍是一个键，就继续取下一跳，直到值不再是键，返回该最终值。

## Agent 配置要点
- Persona/Human：
  - `NESTED_PERSONA`（:42）明确要求“不要停止检索直到确认值不是一个键”。
  - `NESTED_HUMAN`（:44）指明用户只会问与归档内存中文档相关的问题。
- Agent 命名：`kv_task_agent_<model>`，每次运行前会尝试删除同名 Agent，避免污染。
- 检索方式：将 `agent.functions_python["archival_memory_search"]` 指向文本检索函数，确保对 UUID 文本的直接匹配。

## 结果输出
- 文件名模式：`results/nested_kv/nested_kv_results_{baseline}_nesting_{L}_model_{MODEL}_seed_{S}.json`（:274）。
- 字段：
  - `model`：使用的模型名（与 `--model` 一致）。
  - `query_key`：查询的起始键。
  - `query_key_value`：程序计算的“最终值”（真值，用于比对）。
  - `nesting`：嵌套层数。
  - `results`：模型/Agent 的返回。`memgpt` 情况下为 Agent 回复对象；纯基线为模型 `content` 字符串。

## 具体例子（Worked Examples）

示例一：4 层嵌套（`nesting_levels=4`，`seed=0`）

- 随机索引来自文件 `data/random_orderings_100_samples_140_indices_4_levels.jsonl` 第 1 行：
  - `swap_indices = [61, 64, 40, 53]`
- 在原始 `ordered_kv_records`（长度 140）中，这些位置对应的键值为（摘自数据文件首条样本）：
  - idx 61：key `9d4245f5-a60c-4adf-8591-e346d837c400`，value `0663d646-69fb-43eb-a24e-f7cf7532a77a`
  - idx 64：key `675c927d-9ec2-4e6a-876f-1da401ea7086`，value `5172281d-a141-43d5-90f7-0e7abb923b89`
  - idx 40：key `754e8d4c-0945-44b8-82a3-d8a7a9712e3c`，value `7c559300-4122-4252-8fdf-e408e02b1ed5`
  - idx 53：key `e950d989-0b57-451e-ad2b-3e7c380c0573`，value `e7622083-b718-4d45-a362-277193f8d755`
- 嵌套构造（`create_nested_kv_data`）会依次覆盖：
  - 把 key(61) 的值改成 key(64)
  - 把 key(64) 的值改成 key(40)
  - 把 key(40) 的值改成 key(53)
- 查询键：取首个索引 `61` 对应的 key，即 `9d4245f5-a60c-4adf-8591-e346d837c400`。
- 嵌套链条解析（`get_nested_key` 的 while 过程）：
  - `61(key)` → 值变为 `64(key)`（仍是键，继续）
  - `64(key)` → 值变为 `40(key)`（仍是键，继续）
  - `40(key)` → 值变为 `53(key)`（仍是键，继续）
  - `53(key)` → 值为其原始 value `e7622083-b718-4d45-a362-277193f8d755`（不再是键，停止）
- 期望最终答案（真值）：`e7622083-b718-4d45-a362-277193f8d755`
- 复现命令（示例，Ollama DeepSeek + MemGPT）：
  - `python paper_experiments/nested_kv_task/nested_kv.py --model deepseek-r1:70b --task kv_nested --baseline memgpt --nesting_levels 4 --seed 0`
- 结果文件：`results/nested_kv/nested_kv_results_memgpt_nesting_4_model_deepseek-r1:70b_seed_0.json`
  - 其中 `query_key` 与 `query_key_value` 与上述一致；`results` 字段记录了 Agent 的交互事件。

示例二：2 层嵌套（`nesting_levels=2`，`seed=0`）

- 随机索引来自 `data/random_orderings_100_samples_140_indices_2_levels.jsonl` 第 1 行：
  - `swap_indices = [57, 27]`
- 原始键值（摘自同一数据样本）：
  - idx 57：key `3acbe9e0-ee12-4091-96b5-59694a493200`，value `88c7c2df-12b7-4191-9532-535a35ee0ee1`
  - idx 27：key `2df4380e-0e01-44a1-94df-2ab73c9a1458`，value `e3467517-3f75-4ca2-a073-8c0163111e72`
- 嵌套构造：把 key(57) 的值改成 key(27)。
- 查询键：`57` 的 key，即 `3acbe9e0-ee12-4091-96b5-59694a493200`。
- 链条解析：
  - `57(key)` → 值变为 `27(key)`（仍是键，继续）
  - `27(key)` → 最终值 `e3467517-3f75-4ca2-a073-8c0163111e72`（不再是键）
- 期望最终答案：`e3467517-3f75-4ca2-a073-8c0163111e72`
- 复现命令（示例，OpenAI + MemGPT）：
  - `python paper_experiments/nested_kv_task/nested_kv.py --model gpt-4-1106-preview --task kv_nested --baseline memgpt --nesting_levels 2 --seed 0`

## 注意事项与小结
- 若使用本地 Ollama：
  - 需提前 `mkdir -p results/nested_kv`。
  - 建议设置 `no_proxy=localhost,127.0.0.1`，避免代理劫持本地请求（参考同路径的 `run.sh` 与 `plan.md`）。
  - 确保 `nomic-embed-text` 与目标对话模型可用。
- 若 `--baseline` 非 `memgpt`，必须与 `--model` 相同（参数校验在 :258-:260）。
- 代码仅取 `kv_data` 的第一条样本进行实验（:284-:287）。
- 为非 OpenAI 端点追加“只返回答案”的追问，提升答案格式可用性（:151-:154）。
- 调试：将 `utils.DEBUG = True`，方便观察内部日志（:117-:119）。

## 关联文件
- 脚本：`paper_experiments/nested_kv_task/nested_kv.py`
- 工具：`paper_experiments/utils.py`（MemGPT 配置、压缩/JSONL 读取）
- 批量运行示例：`paper_experiments/nested_kv_task/run.sh`
- 操作步骤笔记：`paper_experiments/nested_kv_task/plan.md`

如需我为你的模型/环境生成一条“可直接运行”的命令或最小化示例脚本，请告诉我你的运行环境（OpenAI/Ollama/本地 vLLM）与目标模型名。
