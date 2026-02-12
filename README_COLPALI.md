# Multimodal RAG with ColPali and Qwen2-VL

This script implements a **Multimodal Retrieval-Augmented Generation (RAG)** system using:
- **[ColPali](https://huggingface.co/blog/manu/colpali)**: Document retrieval model for finding relevant documents/images
- **[Qwen2-VL](https://qwenlm.github.io/blog/qwen2-vl/)**: Vision Language Model for generating responses

Based on the [Hugging Face Cookbook](https://huggingface.co/learn/cookbook/en/multimodal_rag_using_document_retrieval_and_vlms).

## 🚀 Features

- **Document Retrieval**: Uses ColPali to efficiently retrieve relevant documents/images based on text queries
- **Multimodal Generation**: Uses Qwen2-VL to generate responses based on retrieved images and text
- **No OCR Required**: Leverages vision-language models instead of complex OCR pipelines
- **GPU Support**: Automatically uses CUDA if available

## 📦 Installation

1. Install dependencies:
```bash
pip install -r requirements_colpali.txt
```

2. Ensure you have a GPU (recommended) or sufficient CPU memory:
   - **GPU**: CUDA-compatible GPU with at least 8GB VRAM recommended
   - **CPU**: Can work but will be slower

## 🔧 Usage

### Basic Usage

```python
from multimodal_rag_colpali_qwen import MultimodalRAG

# Initialize the RAG system
rag = MultimodalRAG(
    colpali_model_name="illuin/colpali-base",
    qwen2vl_model_name="Qwen/Qwen2-VL-2B-Instruct",
    device="cuda"  # or "cpu"
)

# Load your documents/images
document_paths = [
    "path/to/document1.jpg",
    "path/to/document2.jpg",
    # ... more documents
]

rag.load_documents(document_paths)

# Query the system
answer = rag.answer_with_multimodal_rag(
    text_query="What is shown in these documents?",
    top_k=3,  # Retrieve top 3 documents
    max_new_tokens=500
)

print(answer)
```

### Using with Your Processed PDF Images

If you've already processed a PDF with RAG-Anything, you can use those extracted images:

```python
from pathlib import Path
from multimodal_rag_colpali_qwen import MultimodalRAG

# Initialize
rag = MultimodalRAG()

# Load images from your processed PDF
images_dir = Path("./rag_workspace/processed_output/2510.12323v1/hybrid_auto/images")
image_paths = [str(p) for p in images_dir.glob("*.jpg")]

rag.load_documents(image_paths)

# Query about the paper
answer = rag.answer_with_multimodal_rag(
    text_query="What is the architecture of RAG-Anything?",
    top_k=5
)

print(answer)
```

### Running the Script

```bash
python multimodal_rag_colpali_qwen.py
```

## 🎯 How It Works

1. **Document Indexing**: ColPali processes and indexes your documents/images
2. **Query Retrieval**: When you ask a question, ColPali finds the most relevant documents
3. **Multimodal Generation**: Qwen2-VL generates a response based on:
   - The retrieved images
   - Your text query
   - The context from the images

## 📊 Model Options

### ColPali Models
- `illuin/colpali-base`: Base model (recommended for most use cases)
- `illuin/colpali-large`: Larger, more accurate model (requires more memory)

### Qwen2-VL Models
- `Qwen/Qwen2-VL-2B-Instruct`: 2B parameter model (faster, less memory)
- `Qwen/Qwen2-VL-7B-Instruct`: 7B parameter model (more accurate, requires more memory)

## ⚙️ Configuration

You can customize the system by modifying the initialization:

```python
rag = MultimodalRAG(
    colpali_model_name="illuin/colpali-large",  # Use larger model
    qwen2vl_model_name="Qwen/Qwen2-VL-7B-Instruct",  # Use larger VLM
    device="cuda"  # or "cpu"
)
```

## 🔍 Query Parameters

- `top_k`: Number of documents to retrieve (default: 3)
  - Higher values = more context but slower
  - Lower values = faster but may miss relevant info
  
- `max_new_tokens`: Maximum length of generated response (default: 500)
  - Increase for longer, more detailed answers
  - Decrease for faster generation

## 📚 Resources

- [ColPali Paper](https://arxiv.org/pdf/2407.01449)
- [ColPali Repository](https://github.com/illuin-tech/colpali)
- [Qwen2-VL Documentation](https://qwenlm.github.io/blog/qwen2-vl/)
- [Hugging Face Cookbook](https://huggingface.co/learn/cookbook/en/multimodal_rag_using_document_retrieval_and_vlms)

## ⚠️ Notes

- **Resource Intensive**: This system requires substantial computational power
- **GPU Recommended**: Running on CPU will be significantly slower
- **Memory Requirements**: 
  - ColPali base: ~2GB VRAM
  - Qwen2-VL 2B: ~4GB VRAM
  - Qwen2-VL 7B: ~14GB VRAM

## 🆚 Comparison with RAG-Anything

| Feature | RAG-Anything | ColPali + Qwen2-VL |
|---------|--------------|-------------------|
| Document Parsing | MinerU parser | Vision-based retrieval |
| Image Processing | Vision model descriptions | Direct vision-language |
| Knowledge Graph | Yes (LightRAG) | No |
| Setup Complexity | Medium | Low |
| Best For | Structured documents | Visual document retrieval |

## 💡 Tips

1. **Start Small**: Begin with a few documents to test the system
2. **Adjust top_k**: Experiment with different retrieval counts
3. **Use GPU**: If available, always use GPU for better performance
4. **Batch Processing**: For many documents, consider batching the indexing

## 🐛 Troubleshooting

**Out of Memory Error**:
- Use smaller models (colpali-base, Qwen2-VL-2B)
- Reduce number of documents
- Use CPU (slower but less memory)

**Slow Performance**:
- Ensure GPU is being used
- Reduce `top_k` parameter
- Use smaller models

**No Relevant Results**:
- Try different query phrasings
- Increase `top_k` to retrieve more documents
- Check that documents are properly indexed
