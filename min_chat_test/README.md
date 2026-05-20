# Mem0 Chat Demo

Interactive chat demo using Mem0 with remote vLLM, local Qdrant, and Qwen3 embeddings.

## Features

- 🤖 **Remote vLLM**: Connects to Llama-4-Scout model
- 🧠 **Memory System**: Persistent memory using Mem0
- 📚 **Vector Store**: Local Qdrant for embeddings
- 🔍 **Embeddings**: Qwen3-Embedding-0.6B (GPU-accelerated)

## Quick Start

```bash
# Activate conda environment
conda activate mem0

# Run the interactive demo
python demo_mem0_chat.py
```

## Scripts

| Script | Description |
|--------|-------------|
| `demo_mem0_chat.py` | Interactive chat with pre-loaded conversation history |
| `test_vllm_chat.py` | Basic interactive chat test |
| `test_vllm_memory.py` | Memory add/search functionality test |

## Configuration

### Remote vLLM Server
- **URL**: `http://192.168.81.22:8004/v1`
- **Model**: `llama4-scout`
- **API Key**: `EMPTY`

### Embedding Model
- **Model**: `Qwen/Qwen3-Embedding-0.6B`
- **Dimensions**: 1024
- **Device**: CUDA (GPU)

### Vector Store
- **Provider**: Qdrant (local)
- **Path**: `./qdrant_demo`
- **Collection**: `mem0_demo`

## Usage

### Interactive Demo (`demo_mem0_chat.py`)

1. Pre-loads 12 conversation messages into memory
2. Displays all loaded memories
3. Enters interactive chat mode with full context

**Commands:**
- Type any message to chat
- `memory` - View all stored memories
- `quit` / `exit` / `q` - Exit the demo

### Example Session

```
👤 You: what do i like?
🤖 AI: Based on my memories, you like:
  - Japanese cuisine
  - Eating french fries

👤 You: memory
📚 Current Memories:
  1. User likes eating french fries
  2. User enjoys Japanese cuisine
  3. User is allergic to avocados
  ...
```

## Requirements

- Python 3.11+
- `mem0ai`
- `qdrant-client`
- `sentence-transformers`
- CUDA-compatible GPU (for embedding acceleration)

## Dependencies

```bash
pip install mem0ai qdrant-client sentence-transformers
```

## Notes

- Database files (`qdrant_*`) are excluded from git via `.gitignore`
- Model cache: `~/.cache/huggingface/hub/` (~1.2GB for Qwen3 embedding)
- First run downloads the embedding model automatically
