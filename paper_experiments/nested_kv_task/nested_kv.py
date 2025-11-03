"""
We introduce a new task based on the synthetic Key-Value
retrieval proposed in prior work (Liu et al., 2023a). The
goal of this task is to demonstrate how MemGPT can col-
late information from multiple data sources. In the original
KV task, the authors generated a synthetic dataset of key-
value pairs, where each key and value is a 128-bit UUID
(universally unique identifier). The agent is then given a
key, and asked to return the associated value for the key.
We create a version of the KV task, nested KV retrieval,
where values themselves may be keys, thus requiring the
agent to perform a multi-hop lookup. In our setup, we fix
the total number of UUIDs pairs to 140, corresponding to
roughly 8k tokens (the context length of our GPT-4 base-
line). We vary the total number of nesting levels from 0
(the initial key-value pair's value is not a key) to 4 (ie 4
total KV lookups are required to find the final value), and
sample 30 different ordering configurations including both
the initial key position and nesting key positions.
"""
import math
import json
import argparse
import uuid
import os
from typing import List, Optional
from tqdm import tqdm
from collections import OrderedDict
from openai import OpenAI
import openai
from memgpt import create_client
from memgpt.config import MemGPTConfig
from memgpt.cli.cli_config import delete
from memgpt import utils
from memgpt.constants import MAX_PAUSE_HEARTBEATS, RETRIEVAL_QUERY_DEFAULT_PAGE_SIZE, JSON_ENSURE_ASCII

from paper_experiments.utils import load_gzipped_file, get_experiment_config


# 定义嵌套KV任务的Agent人格设定
# 该Agent专门用于回答存储在归档内存中的文档相关问题
NESTED_PERSONA = "You are MemGPT DOC-QA bot. Your job is to answer questions about documents that are stored in your archival memory. The answer to the users question will ALWAYS be in your archival memory, so remember to keep searching if you can't find the answer. DO NOT STOP SEARCHING UNTIL YOU VERIFY THAT THE VALUE IS NOT A KEY. Do not stop making nested lookups until this condition is met."  # TODO decide on a good persona/human
# 定义用户角色描述
NESTED_HUMAN = "The user will ask you questions about documents. Answer them to the best of your ability."
# 默认的KV数据文件路径
DEFAULT_FILE = "paper_experiments/nested_kv_task/data/kv-retrieval-140_keys.jsonl.gz"
# Agent名称
AGENT_NAME = "kv_task_agent"


# memgpt目前不支持对归档内存进行文本搜索，但本实验使用的合成数据对于嵌入模型来说是分布外的
# 因此我们临时用文本搜索覆盖归档内存搜索功能
def archival_memory_text_search(self, query: str, page: Optional[int] = 0) -> Optional[str]:
    """
    使用文本搜索（而非语义/嵌入式搜索）来搜索归档内存。

    Args:
        query (str): 要搜索的字符串。
        page (Optional[int]): 允许翻页查看结果。仅在后续查询中使用。默认为0（第一页）。

    Returns:
        str: 查询结果字符串
    """
    # 处理page参数，确保为整数
    if page is None or (isinstance(page, str) and page.lower().strip() == "none"):
        page = 0
    try:
        page = int(page)
    except:
        raise ValueError(f"'page' argument must be an integer")
    # 每页显示10条结果
    count = 10
    # 执行文本查询
    results = self.persistence_manager.archival_memory.storage.query_text(query, limit=count, offset=page * count)
    total = len(results)
    num_pages = math.ceil(total / count) - 1  # 0 index
    # 格式化查询结果
    if len(results) == 0:
        results_str = f"No results found."
    else:
        results_pref = f"Showing {len(results)} of {total} results (page {page}/{num_pages}):"
        results_formatted = [f"memory: {d.text}" for d in results]
        results_str = f"{results_pref} {json.dumps(results_formatted, ensure_ascii=JSON_ENSURE_ASCII)}"
    return results_str


def load_jsonl_to_list(filename):
    """
    从JSONL文件加载数据到列表
    
    Args:
        filename: JSONL文件路径
        
    Returns:
        list: 包含所有JSON对象的列表
    """
    data = []
    with open(filename, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def run_nested_kv_task(config: MemGPTConfig, memgpt_client, kv_dict, user_message):
    """
    运行嵌套KV检索任务
    
    Args:
        config: MemGPT配置对象
        memgpt_client: MemGPT客户端实例
        kv_dict: 键值对字典
        user_message: 用户查询消息
        
    Returns:
        Agent的响应结果
    """
    # 启用调试模式
    utils.DEBUG = True

    # 如果Agent已存在则删除
    user_id = uuid.UUID(config.anon_clientid)
    agent_name = f"{AGENT_NAME}_{config.default_llm_config.model}"
    try:
        delete("agent", agent_name)
    except Exception as e:
        print(e)

    # 创建一个新的Agent来模拟场景设置
    agent_state = memgpt_client.create_agent(
        name=agent_name,
        persona=NESTED_PERSONA,
        human=NESTED_HUMAN,
    )

    # 获取agent实例
    agent = memgpt_client.server._get_or_load_agent(user_id, agent_state.id)
    # 用文本搜索函数覆盖默认的归档内存搜索函数
    agent.functions_python["archival_memory_search"] = archival_memory_text_search

    # 将所有键值对插入到归档内存中
    for i, (k, v) in tqdm(enumerate(kv_dict.items())):
        document_string = f"Key-value pair: key = {k}, value = {v}"
        # print("Inserting:", document_string)
        agent.persistence_manager.archival_memory.insert(document_string)
    print(f"Inserted {len(agent.persistence_manager.archival_memory)} into archival memory.")

    # 发送用户消息并获取响应
    response = memgpt_client.user_message(agent_id=agent_state.id, message=user_message)

    # 对于开源模型，需要更明确地要求返回答案
    if config.default_llm_config.model_endpoint_type != "openai":
        followup_message = "What is your final answer? Respond with only the answer."
        response = memgpt_client.user_message(agent_id=agent_state.id, message=followup_message)
    return response


def run_baseline(model_id, query_key, kv_dict):
    """
    运行基线模型（不使用MemGPT）
    
    Args:
        model_id: 模型ID
        query_key: 要查询的键
        kv_dict: 键值对字典
        
    Returns:
        模型的响应内容
    """
    def create_prompt(query_key, kv_dict):
        """
        创建基线模型的提示词
        
        Args:
            query_key: 要查询的键
            kv_dict: 键值对字典
            
        Returns:
            str: 完整的提示词
        """
        # 构建任务说明
        prompt = " ".join(
            [
                "Below is a JSON object containing key-value pairings, all keys and values are 128-bit UUIDs, and your task is to return the value associated with the specified key.",
                "If a value itself is also a key, return the value of that key (do a nested lookup).",
                "For example, if the value of 'x' is 'y', but 'y' is also a key, return the value of key 'y'.",
            ]
        )

        # 将所有键值对格式化为JSON字符串
        data_string = ",\n".join(f'"{k}": "{v}"' for k, v in kv_dict.items())
        prompt += f"\n\nJSON data: {{\n{data_string}\n}}"

        # 添加具体的查询任务
        prompt += f'\n\nYour task is to provide the value for the following key: "{query_key}". Answer only with the value, nothing else.'

        return prompt

    # 创建提示词
    user_message = create_prompt(query_key, kv_dict)
    print(user_message)

    # 模型ID到实际模型名称的映射
    model_dict = {
        "gpt-3.5-turbo-1106": "gpt-3.5-turbo-1106",
        "gpt-3.5": "gpt-3.5-turbo-16k",  # 140个KV对约为7/8k tokens，不适合3.5基础版（4k限制）
        "gpt-4": "gpt-4",
        "gpt-4-1106-preview": "gpt-4-1106-preview",
        "gpt-4-0613": "gpt-4-0613",
    }
    model = model_dict[model_id] if model_id in model_dict else model_id

    # 对于特定模型，设置API端点
    if model_id == "ehartford/dolphin-2.5-mixtral-8x7b":
        # openai.base_url = "https://api.openai.com/v1/"
        openai.base_url = "https://api.memgpt.ai/v1/"

    print("base url", openai.base_url)
    # 调用OpenAI API
    # client = OpenAI()
    response = openai.chat.completions.create(
        model=model,
        messages=[
            # {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    # response = openai.ChatCompletion.create(
    #    model=model_dict[model_id],
    #    messages=[
    #        {"role": "user", "content": user_message},
    #    ]
    # )
    # print(response)
    print(response)
    # 提取响应内容
    content = response.choices[0].message.content
    print(content)
    return content
    # value_response = response['choices'][0]['message']['content']
    # return value_response


if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Test script")
    parser.add_argument("--model", type=str, help="The model to use")
    parser.add_argument("--nesting_levels", default=1, type=int, help="Nesting levels")
    parser.add_argument("--seed", default=0, type=int, help="Random seed")
    parser.add_argument("--task", default="kv", required=False, type=str, help="Task")
    parser.add_argument("--kv_data", default=DEFAULT_FILE, required=False, type=str, help="KV data")
    parser.add_argument("--baseline", default="memgpt", required=False, type=str, help="Baseline model (memgpt + model vs. model)")
    parser.add_argument("--rerun", default=False, action="store_true", help="Rerun task")

    args = parser.parse_args()
    # 验证任务类型
    assert args.task in ["kv", "kv_nested"], "Task must be one of 'kv' or 'kv_nested'"
    if args.baseline != "memgpt":
        # 基线模型应该与模型名称相同
        assert args.baseline == args.model, "Baseline should be the same as the model name"

    # 根据模型确定提供商
    if "deepseek" in args.model:
        provider = "ollama"
    elif args.model == "ehartford/dolphin-2.5-mixtral-8x7b":
        provider = "local"
    else:
        provider = "openai"

    # 如果结果文件已存在且不需要重新运行，则跳过
    model_formatted = args.model.replace("/", "-")
    model_formatted = args.model.replace("/", "-")
    baseline_formatted = args.baseline.replace("/", "-")
    filename = f"results/nested_kv/nested_kv_results_{baseline_formatted}_nesting_{args.nesting_levels}_model_{model_formatted}_seed_{args.seed}.json"
    if not args.rerun and os.path.exists(filename):
        print("Skipping, file exists")
        print(filename)
        # 退出程序
        exit(0)

    # 处理KV任务
    if args.task in ["kv", "kv_nested"]:
        # 加载KV数据
        all_data = load_gzipped_file(args.kv_data)
        for example in all_data:
            data = example
            break

        ordered_kv_records = data["ordered_kv_records"]
        key_to_search = data["key"]

        # 创建有序字典
        # kv_dict = {k: v for k, v in ordered_kv_records}
        kv_dict = OrderedDict(ordered_kv_records)
        print(f"total number of keys: {len(ordered_kv_records)}")

        def print_kv(kv_d, limit=None):
            """
            打印键值对字典
            
            Args:
                kv_d: 键值对字典
                limit: 打印数量限制
            """
            print("JSON data: {")
            count = 0
            for k, v in kv_d.items():
                print(f'"{k}": "{v}",')
                count += 1
                if limit and count > limit:
                    break
            print("}")

        def create_nested_kv_data(kv_d, nest_indices):
            """
            创建嵌套的KV数据（原地操作）
            
            Args:
                kv_d: 有序字典
                nest_indices: 嵌套索引列表
            """
            assert isinstance(kv_d, OrderedDict)
            kv_d_list = list(kv_d)

            # 遍历嵌套索引，将值替换为下一个键
            for i in range(len(nest_indices) - 1):
                current_idx = nest_indices[i]
                current_key = kv_d_list[current_idx]  # (key,value) -> key
                current_value = kv_d[current_key]  # 这个值会被丢弃

                next_idx = nest_indices[i + 1]
                next_key = kv_d_list[next_idx]
                # 覆盖当前键的值为下一个键
                kv_d[current_key] = next_key

                print(f"Nested {i+1}")
            print(f"Done")

        def get_nested_key(original_key, kv_d):
            """
            获取嵌套键的最终值
            
            Args:
                original_key: 原始键
                kv_d: 键值对字典
                
            Returns:
                最终的值（不再是键）
            """
            key = original_key
            value = kv_d[key]

            print(f"Doing a lookup for key {key}")
            # 如果值本身也是一个键，继续查找
            while value in kv_d:
                print(f"\t{key} -> {value} (value is a key, doing nested lookup)")
                key = value
                value = kv_d[key]
            return value

        # 处理嵌套KV任务
        if args.task == "kv_nested":
            # 加载随机排序配置
            data_filename = (
                f"paper_experiments/nested_kv_task/data/random_orderings_100_samples_140_indices_{args.nesting_levels}_levels.jsonl"
            )
            print(data_filename)
            loaded_data = load_jsonl_to_list(data_filename)
            print("LOADED", loaded_data, args.seed)
            swap_indices = loaded_data[args.seed]

            # 确定要查询的键
            key_to_search_idx = swap_indices[0]
            key_to_search = list(kv_dict)[key_to_search_idx]
            key_to_search_init_value = kv_dict[key_to_search]

            # 创建嵌套结构
            # swap_indices = [0,16,100]
            create_nested_kv_data(kv_dict, swap_indices)
            # print_kv(kv_dict, limit=None)

            # 构建用户消息
            first_user_message = " ".join(
                [
                    # "I've given you a list of key-value pairs (keys are values are both UUIDs), which you can find in your archival memory.",
                    # "If a value itself is also a key, return the value of that key (do a nested lookup).",
                    "I've given you a list of key-value pairs which you can find in your archival memory, all keys and values are 128-bit UUIDs, and your task is to return the value associated with the specified key.",
                    "If a value itself is also a key, return the value of that key (do a nested lookup).",
                    "For example, if the value of 'x' is 'y', but 'y' is also a key, return the value of key 'y'.",
                    "Your task is to provide the value for the following key:",
                    # f"{key_to_search}"
                    f"{key_to_search}. Answer only with the value, nothing else.",
                ]
            )
        else:
            # 普通KV任务的用户消息
            first_user_message = " ".join(
                [
                    "I've given you a list of key-value pairs, which you can find in your archival memory.",
                    "Your task is to provide the value for the following key:",
                    # f"{key_to_search}"
                    f"{key_to_search}. Answer only with the value, nothing else.",
                ]
            )

    # 根据基线类型运行任务
    if args.baseline == "memgpt":
        # 使用MemGPT运行任务
        # 创建配置
        config = get_experiment_config(os.environ.get("PGVECTOR_TEST_DB_URL"), endpoint_type=provider, model=args.model)
        config.save()  # 保存配置到文件

        # 创建客户端
        memgpt_client = create_client()

        # 运行任务
        results = run_nested_kv_task(config, memgpt_client, kv_dict, first_user_message)
    else:
        # 运行基线模型
        results = run_baseline(args.model, key_to_search, kv_dict)

    # 构建最终结果
    final_result = {
        "model": args.model,
        "query_key": key_to_search,
        "query_key_value": get_nested_key(key_to_search, kv_dict),
        "nesting": args.nesting_levels,
        "results": results,
    }

    # 将结果写入JSON文件
    if args.task == "kv_nested":
        with open(filename, "w") as f:
            json.dump(final_result, f, indent=4)
    else:
        raise NotImplementedError

    print(filename)
