#!/usr/bin/env python3
"""Interactive Chat Demo - Remote vLLM + Local Qdrant + Qwen3 Embedding"""

from mem0 import Memory

# Configuration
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
            'model_kwargs': {'device': 'cuda'},
        }
    },
    'vector_store': {
        'provider': 'qdrant',
        'config': {
            'collection_name': 'mem0_chat',
            'path': '/home/ai_kate/mem0/qdrant_chat',
            'embedding_model_dims': 1024,
        }
    }
}

def main():
    import shutil
    import os

    # Clear old data
    db_path = '/home/ai_kate/mem0/qdrant_chat'
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    print("Creating Memory instance...")
    memory = Memory.from_config(config)

    user_id = "user123"
    print(f"\nUser ID: {user_id}")
    print("=" * 60)
    print("🤖 Start chatting! Type 'quit' to exit, 'memory' to view memories")
    print("=" * 60)

    while True:
        user_input = input("\n👤 You: ").strip()

        if not user_input:
            continue
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        if user_input.lower() == 'memory':
            print("\n📚 Current Memories:")
            all_memories = memory.get_all(filters={'user_id': user_id})
            if 'results' in all_memories and all_memories['results']:
                for i, m in enumerate(all_memories['results'], 1):
                    print(f"  {i}. {m.get('memory', 'N/A')}")
            else:
                print("  No memories yet")
            continue

        # Add to memory
        memory.add(
            messages=[{'role': 'user', 'content': user_input}],
            user_id=user_id
        )

        # Search relevant memories
        relevant = memory.search(
            query=user_input,
            filters={'user_id': user_id},
            limit=3
        )

        # Build context
        context_messages = []
        if 'results' in relevant and relevant['results']:
            memories_text = "\n".join([f"- {r.get('memory', '')}" for r in relevant['results']])
            context_messages.append({
                'role': 'system',
                'content': f"These are memories about user {user_id}:\n{memories_text}\nPlease answer based on these memories."
            })

        context_messages.append({'role': 'user', 'content': user_input})

        # Call LLM
        from mem0.llms.vllm import VllmLLM
        from mem0.configs.llms.vllm import VllmConfig

        llm_config = VllmConfig(
            vllm_base_url='http://192.168.81.22:8004/v1',
            model='llama4-scout',
            api_key='EMPTY',
        )
        llm = VllmLLM(llm_config)

        response = llm.generate_response(context_messages)
        print(f"\n🤖 AI: {response}")

if __name__ == '__main__':
    main()
