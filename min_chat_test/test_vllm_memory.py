#!/usr/bin/env python3
"""测试远程 vLLM + 本地 Qdrant + sentence-transformers"""

from mem0 import Memory

# 完整配置
config = {
    'llm': {
        'provider': 'vllm',
        'config': {
            'vllm_base_url': 'http://192.168.81.22:8004/v1',
            'model': 'llama4-scout',
            'api_key': 'EMPTY',
        }
    },
    'embedder': {
        'provider': 'huggingface',
        'config': {
            'model': 'Qwen/Qwen3-Embedding-0.6B',
            'model_kwargs': {
                'device': 'cuda',  # 使用 GPU
            }
        }
    },
    'vector_store': {
        'provider': 'qdrant',
        'config': {
            'collection_name': 'mem0_test_v2',  # 新 collection 名
            'path': '/home/ai_kate/mem0/qdrant_db_new',  # 绝对路径
            'embedding_model_dims': 1024,  # Qwen3 是 1024 维
        }
    }
}

def main():
    print('Creating Memory instance...')
    memory = Memory.from_config(config)

    # 测试 1: 添加记忆
    print('\n--- Test 1: Adding memories ---')
    memory.add(
        messages=[{'role': 'user', 'content': '我喜欢机器学习和 Python 编程'}],
        user_id='user123'
    )
    print('Added: 我喜欢机器学习和 Python 编程')

    memory.add(
        messages=[{'role': 'user', 'content': '我的工作是在实验室做 AI 研究'}],
        user_id='user123'
    )
    print('Added: 我的工作是在实验室做 AI 研究')

    memory.add(
    messages=[{'role': 'user', 'content': '我的change工作是在实验室做hr'}],
    user_id='user123'
    )
    print('Added: 我的change工作是在实验室做hr')

    # 测试 2: 搜索记忆
    print('\n--- Test 2: Searching memories ---')
    results = memory.search(
        query='用户喜欢什么？',
        filters={'user_id': 'user123'},
        limit=3
    )
    print('Query: 用户喜欢什么？')
    print(f'Results type: {type(results)}')
    if isinstance(results, dict) and 'results' in results:
        for r in results['results']:
            print(f'  - {r.get("memory", "N/A")}')
    elif isinstance(results, list):
        for r in results:
            print(f'  - {r if isinstance(r, str) else r.get("memory", "N/A")}')

    # 测试 3: 获取所有记忆
    print('\n--- Test 3: Get all memories ---')
    all_memories = memory.get_all(filters={'user_id': 'user123'})
    print(f'All memories type: {type(all_memories)}')
    if isinstance(all_memories, dict) and 'results' in all_memories:
        print(f'Total memories: {len(all_memories["results"])}')
        for m in all_memories['results']:
            print(f'  - {m.get("memory", "N/A")}')
    elif isinstance(all_memories, list):
        print(f'Total memories: {len(all_memories)}')
        for m in all_memories:
            print(f'  - {m if isinstance(m, str) else m.get("memory", "N/A")}')

    print('\n✅ All tests passed!')

if __name__ == '__main__':
    main()
