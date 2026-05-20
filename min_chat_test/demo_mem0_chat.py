#!/usr/bin/env python3
"""
Mem0 Chat Demo - Interactive with Pre-loaded Memory
====================================================
This script:
1. Pre-loads the conversation history into memory
2. Then allows interactive chatting with full context
"""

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
            'collection_name': 'mem0_demo',
            'path': '/home/ai_kate/mem0/qdrant_demo',
            'embedding_model_dims': 1024,
        }
    }
}

# Pre-defined conversation history to load
HISTORY_MESSAGES = [
    "i feel tired and hungry today",
    "i like eating french fries",
    "i like japanese food",
    "i am allergic to avocados",
    "do u have japanese vegan food choice, do u have advocado choice",
    "i feel awake now, do you recommend me eat advocado",
    "i feel exciting now, wut do you recommend to eat",
    "i feel too exicited to eat",
    "i feel too exicited to eat, so i feel sick to eat now",
    "i hate working",
    "i really hate working",
    "i really really dont like working",
]

def load_history(memory, user_id):
    """Load conversation history into memory"""
    print("\n📥 Loading conversation history...")
    for msg in HISTORY_MESSAGES:
        memory.add(
            messages=[{'role': 'user', 'content': msg}],
            user_id=user_id
        )
    print(f"✅ Loaded {len(HISTORY_MESSAGES)} messages into memory")

def show_memories(memory, user_id):
    """Display all current memories"""
    print("\n📚 Current Memories:")
    print("-" * 50)
    all_memories = memory.get_all(filters={'user_id': user_id})
    if 'results' in all_memories and all_memories['results']:
        for i, m in enumerate(all_memories['results'], 1):
            print(f"  {i}. {m.get('memory', 'N/A')}")
    else:
        print("  No memories stored yet")
    print("-" * 50)

def chat_interactive(memory, user_id, llm):
    """Interactive chat session"""
    print("\n" + "=" * 70)
    print("💬 Interactive Chat Mode")
    print("Commands: 'memory' (view memories) | 'quit' (exit)")
    print("=" * 70)

    while True:
        user_input = input("\n👤 You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break

        if user_input.lower() == 'memory':
            show_memories(memory, user_id)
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
            limit=5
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
        response = llm.generate_response(context_messages)
        print(f"\n🤖 AI: {response}")

def main():
    import shutil
    import os

    # Clear old data for fresh demo
    db_path = '/home/ai_kate/mem0/qdrant_demo'
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    print("=" * 70)
    print("🧠 Mem0 Chat Demo - Interactive with Pre-loaded Memory")
    print("=" * 70)
    print("\nInitializing Memory system...")
    memory = Memory.from_config(config)

    user_id = "user123"
    print(f"✅ Memory ready! User ID: {user_id}")

    # Initialize LLM
    from mem0.llms.vllm import VllmLLM
    from mem0.configs.llms.vllm import VllmConfig

    llm_config = VllmConfig(
        vllm_base_url='http://192.168.81.22:8004/v1',
        model='llama4-scout',
        api_key='EMPTY',
    )
    llm = VllmLLM(llm_config)

    # Load conversation history
    load_history(memory, user_id)

    # Show loaded memories
    show_memories(memory, user_id)

    # Start interactive chat
    chat_interactive(memory, user_id, llm)

if __name__ == '__main__':
    main()
