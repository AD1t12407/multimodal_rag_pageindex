# PageIndex: Reasoning-Based RAG Pipeline

A **vectorless, reasoning-based Retrieval-Augmented Generation (RAG)** system that uses document structure and LLM reasoning instead of traditional vector embeddings.

---

## Quick Start for New PDFs

```bash
# 1. Install dependencies
pip install openai anthropic PyPDF2 requests python-dotenv
git clone https://github.com/VectifyAI/PageIndex.git
pip install -r PageIndex/requirements.txt

# 2. Set your OpenAI API key
export OPENAI_API_KEY="sk-your-key-here"

# 3. Generate tree structure from your PDF
python3 PageIndex/run_pageindex.py \
  --pdf_path /path/to/your/document.pdf \
  --model gpt-4o \
  --max-pages-per-node 10 \
  --if-add-node-summary yes

# 4. Update TREE_PATH in notebook cell-12 to point to your new JSON file
# 5. Run the notebook cells and start querying!
```

---

## Overview

Unlike traditional RAG systems that rely on vector databases and chunking, PageIndex:

- **No Vector Database** - Uses document structure and LLM reasoning for retrieval
- **No Chunking** - Documents organized into natural sections
- **Human-like Retrieval** - Simulates how experts navigate documents through tree search
- **Explainable** - Traceable reasoning process with page references

## How It Works

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   PDF Document  │────▶│  Tree Generation │────▶│  JSON Structure │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Final Answer   │◀────│  LLM Reasoning   │◀────│  User Question  │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

### Step 1: Tree Generation
The PDF is processed to create a hierarchical JSON structure representing the document's table of contents with summaries for each section.

```json
{
  "doc_name": "camera_manual.pdf",
  "structure": [
    {
      "title": "Shooting Landscapes",
      "start_index": 50,
      "end_index": 51,
      "node_id": "0028",
      "summary": "Instructions for landscape photography mode..."
    }
  ]
}
```

### Step 2: Reasoning-Based Retrieval
When a user asks a question, the LLM:
1. Analyzes the tree structure (like scanning a table of contents)
2. Identifies relevant sections using reasoning
3. Extracts context from selected nodes
4. Generates an answer with page references

## Quick Start

### Prerequisites

- Python 3.8+
- OpenAI API key (or Anthropic API key)
- Jupyter Notebook or JupyterLab

### Installation

1. **Clone the repository and install dependencies:**

```bash
# Install required packages
pip install openai anthropic PyPDF2 requests python-dotenv

# Clone PageIndex (if not already present)
git clone https://github.com/VectifyAI/PageIndex.git

# Install PageIndex requirements
pip install -r PageIndex/requirements.txt
```

2. **Set up your API key:**

Create a `.env` file in the `PageIndex/` directory:
```
CHATGPT_API_KEY=your_openai_api_key_here
```

Or set it as an environment variable:
```bash
export OPENAI_API_KEY="your_openai_api_key_here"
```

### Running the Pipeline

1. **Open the notebook:**
```bash
jupyter notebook "pageindex_reasoning_rag_complete (1).ipynb"
```

2. **Run cells in order:**
   - Cell 2-6: Install dependencies and import libraries
   - Cell 8: Download/specify your PDF
   - Cell 10: Generate the tree structure (or skip if you have a pre-generated JSON)
   - Cell 12: Load the tree structure
   - Cell 14-18: Define helper functions and retrieval logic
   - Cell 20+: Run queries

---

## Using Your Own PDF (Step-by-Step)

### Step 1: Generate Tree Structure

Run the PageIndex script on your PDF:

```bash
python3 PageIndex/run_pageindex.py \
  --pdf_path /path/to/your/document.pdf \
  --model gpt-4o \
  --max-pages-per-node 10 \
  --if-add-node-summary yes
```

**Options:**
| Flag | Description |
|------|-------------|
| `--pdf_path` | Path to your PDF file |
| `--model` | LLM model (`gpt-4o`, `gpt-4o-mini`, `gpt-4-turbo`) |
| `--max-pages-per-node` | Max pages per section (default: 10) |
| `--if-add-node-summary` | Generate summaries (`yes`/`no`) |

This creates a JSON file like `your_document_structure.json` in the PageIndex directory.

### Step 2: Move the JSON File

```bash
mv PageIndex/*_structure.json results/
```

### Step 3: Update the Notebook

In **cell-12**, change the `TREE_PATH` to your new file:

```python
TREE_PATH = "results/your_document_structure.json"

with open(TREE_PATH, 'r') as f:
    tree_data = json.load(f)

# IMPORTANT: Extract the structure array from the wrapper object
if isinstance(tree_data, dict) and "structure" in tree_data:
    page_index_tree = tree_data["structure"]
else:
    page_index_tree = tree_data
```

### Step 4: Run and Query

1. Restart the kernel
2. Run cells: 6 → 12 → 16 → 18
3. Run query cells (20+) or use the interactive Q&A

---

## Using a Pre-generated Tree

If you already have a structure JSON file, just update cell-12 with the path and run the notebook.

## Project Structure

```
multimodal_rag/
├── README.md
├── pageindex_reasoning_rag_complete (1).ipynb  # Main notebook
├── PageIndex/                                   # PageIndex library
│   ├── run_pageindex.py                        # Tree generation script
│   ├── .env                                    # API keys
│   └── requirements.txt
├── results/                                     # Generated tree structures
│   └── eosrt3-eos1100d-bim2-c-en_structure.json
└── data/                                        # PDF documents
    └── your_document.pdf
```

## Key Components

### Tree Structure JSON Format

Each node in the tree contains:

| Field | Description |
|-------|-------------|
| `node_id` | Unique identifier (e.g., "0028") |
| `title` | Section title |
| `start_index` | Starting page number |
| `end_index` | Ending page number |
| `summary` | LLM-generated summary of the section content |
| `nodes` | (Optional) Child nodes for hierarchical structures |

### Core Functions

#### `reasoning_based_retrieval(question, index_tree, model, max_nodes)`

Main retrieval function that:
1. Builds a tree summary for the LLM
2. Uses LLM reasoning to select relevant nodes
3. Extracts context from selected nodes
4. Generates a final answer

```python
result = reasoning_based_retrieval(
    question="How do I shoot landscapes?",
    index_tree=page_index_tree,
    model="gpt-4o",
    max_nodes=5
)

print(result['answer'])
print(result['selected_nodes'])  # e.g., ['0028', '0022', '0023']
print(result['confidence'])       # e.g., 'high'
```

#### Helper Functions

- `get_all_node_ids(tree)` - Extract all node IDs from tree
- `find_node_by_id(tree, target_id)` - Find a specific node
- `get_node_context(node)` - Extract text content from a node
- `build_tree_summary(tree, max_level)` - Create compact tree summary for LLM

## Troubleshooting

### "N/A: Untitled" Error

**Problem:** The LLM can't find relevant sections, returns empty results.

**Cause:** The tree structure isn't being loaded correctly - you're passing the wrapper object instead of the array.

**Solution:** Ensure you're extracting the `structure` array in cell-12:
```python
if isinstance(tree_data, dict) and "structure" in tree_data:
    page_index_tree = tree_data["structure"]  # Extract the array, not the whole object
```

### Nodes with "Error" Summary

**Problem:** Some sections show `"summary": "Error"` in the JSON, causing incomplete answers.

**Cause:** The tree generation failed to summarize those pages (API timeout, rate limit, etc.).

**Solutions:**
1. Regenerate the tree with PageIndex (recommended)
2. Manually add summaries to the JSON file
3. Use a faster/cheaper model: `--model gpt-4o-mini`

### Tree Generation Fails

**Problem:** `run_pageindex.py` errors out.

**Common causes & fixes:**
| Error | Solution |
|-------|----------|
| `CHATGPT_API_KEY not found` | Create `PageIndex/.env` with `CHATGPT_API_KEY=sk-...` |
| `Rate limit exceeded` | Wait and retry, or use `gpt-4o-mini` |
| `PDF not found` | Use absolute path to PDF |
| `Module not found` | Run `pip install -r PageIndex/requirements.txt` |

### Kernel State Issues

**Problem:** Changes to cells don't take effect.

**Solution:**
1. Save the notebook (Cmd+S)
2. Restart the kernel (Kernel → Restart)
3. Run cells in order from the beginning

### API Key Issues

**Problem:** `AuthenticationError` or `Invalid API Key`

**Solution:** Make sure your key is set correctly:
```bash
# Option 1: Environment variable
export OPENAI_API_KEY="sk-your-key-here"

# Option 2: .env file in PageIndex directory
echo 'CHATGPT_API_KEY=sk-your-key-here' > PageIndex/.env
```

## Comparison: PageIndex vs Vector RAG

| Aspect | Vector RAG | PageIndex |
|--------|-----------|----------|
| **Retrieval Method** | Semantic similarity (embeddings) | Reasoning + structure |
| **Chunking** | Required (loses context) | Not needed (natural sections) |
| **Explainability** | Black box | Traceable reasoning path |
| **Infrastructure** | Vector DB required | Just JSON + LLM |
| **Best For** | Short queries, simple docs | Long documents, complex queries |

## Use Cases

- Technical manuals and documentation
- Legal documents and contracts
- Financial reports (10-K, annual reports)
- Academic papers and research
- Any document with clear hierarchical structure

## Resources

- [PageIndex GitHub](https://github.com/VectifyAI/PageIndex)
- [PageIndex Documentation](https://docs.pageindex.ai/)
- [Original Paper/Blog](https://pageindex.ai/blog/pageindex-intro)

## License

MIT License - Based on [PageIndex by Vectify AI](https://vectify.ai)
