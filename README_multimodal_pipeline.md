# Multimodal RAG Pipeline

A comprehensive Retrieval-Augmented Generation (RAG) system that processes both text and images from PDF documents, based on the [NVIDIA Multimodal RAG approach](https://developer.nvidia.com/blog/an-easy-introduction-to-multimodal-retrieval-augmented-generation/).

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                                   PDF DOCUMENT                                       │
│                              (Text + Embedded Images)                                │
└─────────────────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
                       ┌─────────────────────────────────────┐
                       │           PDF PROCESSOR              │
                       │            (PyMuPDF)                 │
                       │                                     │
                       │  • page.get_text() → text blocks    │
                       │  • page.get_images() → raw images   │
                       │  • Saves images to disk             │
                       └─────────────────────────────────────┘
                                         │
                    ┌────────────────────┴────────────────────┐
                    │                                         │
                    ▼                                         ▼
┌─────────────────────────────────────┐     ┌─────────────────────────────────────────┐
│         TEXT BLOCKS                 │     │              IMAGES                      │
│                                     │     │                                         │
│  List of dictionaries:              │     │  Saved to ./output/images/              │
│  {                                  │     │  page1_img1.png                         │
│    'page': 1,                       │     │  page1_img2.jpg                         │
│    'text': "...",                   │     │  page2_img1.png                         │
│    'type': 'text'                   │     │  ...                                    │
│  }                                  │     │                                         │
└─────────────────────────────────────┘     └─────────────────────────────────────────┘
                    │                                         │
                    │                                         ▼
                    │                       ┌─────────────────────────────────────────┐
                    │                       │        IMAGE CLASSIFIER                 │
                    │                       │           (CLIP)                        │
                    │                       │                                         │
                    │                       │  Zero-shot classification:              │
                    │                       │  • "chart/graph/plot" vs                │
                    │                       │  • "general photo/illustration"         │
                    │                       │                                         │
                    │                       │  Uses cosine similarity between         │
                    │                       │  image embedding and text labels        │
                    │                       └─────────────────────────────────────────┘
                    │                                         │
                    │                          ┌──────────────┴──────────────┐
                    │                          │                             │
                    │                          ▼                             ▼
                    │              ┌─────────────────────┐     ┌─────────────────────┐
                    │              │   CHART/PLOT        │     │   GENERAL IMAGE     │
                    │              │                     │     │                     │
                    │              └─────────────────────┘     └─────────────────────┘
                    │                          │                             │
                    │                          ▼                             ▼
                    │              ┌─────────────────────┐     ┌─────────────────────┐
                    │              │  CHART DESCRIBER    │     │  IMAGE CAPTIONER    │
                    │              │  (BLIP-VQA)         │     │  (BLIP-Large)       │
                    │              │                     │     │                     │
                    │              │  Asks questions:    │     │  Generates caption: │
                    │              │  • "What type of    │     │  "A photo of..."    │
                    │              │    chart is this?"  │     │                     │
                    │              │  • "What does it    │     │                     │
                    │              │    show?"           │     │                     │
                    │              │  • "What are the    │     │                     │
                    │              │    trends?"         │     │                     │
                    │              └─────────────────────┘     └─────────────────────┘
                    │                          │                             │
                    │                          └──────────────┬──────────────┘
                    │                                         │
                    │                                         ▼
                    │                       ┌─────────────────────────────────────────┐
                    │                       │        IMAGE DESCRIPTIONS               │
                    │                       │                                         │
                    │                       │  {                                      │
                    │                       │    'path': './images/chart.png',        │
                    │                       │    'type': 'chart',                     │
                    │                       │    'description': "This is a bar        │
                    │                       │     chart showing performance..."       │
                    │                       │  }                                      │
                    │                       └─────────────────────────────────────────┘
                    │                                         │
                    ▼                                         │
┌─────────────────────────────────────┐                       │
│          TEXT CHUNKER               │                       │
│                                     │                       │
│  RecursiveCharacterTextSplitter     │                       │
│  (word-based splitting)             │                       │
│                                     │                       │
│  chunk_size = 512 words             │                       │
│  chunk_overlap = 50 words           │                       │
│                                     │                       │
│  Adds metadata:                     │                       │
│  • page number                      │                       │
│  • chunk_id                         │                       │
│  • source file                      │                       │
└─────────────────────────────────────┘                       │
                    │                                         │
                    ▼                                         │
┌─────────────────────────────────────┐                       │
│          TEXT CHUNKS                │                       │
│                                     │                       │
│  List of chunk dictionaries with    │                       │
│  overlapping content for context    │                       │
└─────────────────────────────────────┘                       │
                    │                                         │
                    └─────────────────┬───────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │         UNIFIED TEXT COLLECTION         │
                    │                                         │
                    │  All content converted to text:         │
                    │  • Text chunks (from PDF text)          │
                    │  • Image descriptions (from MLLMs)      │
                    │                                         │
                    │  Each item has metadata tracking:       │
                    │  • type: 'text' or 'image'              │
                    │  • page number                          │
                    │  • source file                          │
                    │  • image_path (if image)                │
                    └─────────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │          EMBEDDING MODEL                │
                    │     (SentenceTransformer)               │
                    │                                         │
                    │  Model: all-MiniLM-L6-v2                │
                    │  Dimension: 384                         │
                    │                                         │
                    │  Converts all text to dense vectors     │
                    │  for semantic similarity search         │
                    └─────────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │           VECTOR DATABASE               │
                    │             (ChromaDB)                  │
                    │                                         │
                    │  Persistent storage at ./vector_db/     │
                    │                                         │
                    │  Stores:                                │
                    │  • embeddings (384-dim vectors)         │
                    │  • documents (original text)            │
                    │  • metadatas (type, page, path, etc.)   │
                    │  • ids (unique identifiers)             │
                    │                                         │
                    │  Uses HNSW index with cosine distance   │
                    └─────────────────────────────────────────┘
                                      │
═══════════════════════════════════════════════════════════════════════════════════════
                                      │         QUERY TIME
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │            USER QUERY                   │
                    │   "What does the performance chart      │
                    │    show about RAG systems?"             │
                    └─────────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │          QUERY EMBEDDING                │
                    │     (SentenceTransformer)               │
                    │                                         │
                    │  Same model as indexing time            │
                    │  query → 384-dim vector                 │
                    └─────────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │         SIMILARITY SEARCH               │
                    │           (ChromaDB)                    │
                    │                                         │
                    │  Cosine similarity search               │
                    │  Returns top-k results (default k=5)    │
                    │                                         │
                    │  Results include:                       │
                    │  • documents (matched text)             │
                    │  • metadatas (type, page, image_path)   │
                    │  • distances (for similarity score)     │
                    └─────────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │        RETRIEVED CONTEXTS               │
                    │                                         │
                    │  Mixed results from text AND images:    │
                    │                                         │
                    │  [1] Text chunk from page 5             │
                    │      similarity: 0.89                   │
                    │                                         │
                    │  [2] Chart description from page 3      │
                    │      similarity: 0.85                   │
                    │      image_path: ./images/chart.png     │
                    │                                         │
                    │  [3] Text chunk from page 3             │
                    │      similarity: 0.82                   │
                    │      ...                                │
                    └─────────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │         PROMPT CONSTRUCTION             │
                    │                                         │
                    │  Builds prompt with all contexts:       │
                    │                                         │
                    │  "Based on the following contexts,      │
                    │   answer the question.                  │
                    │                                         │
                    │   Context 1 (from text): ...            │
                    │   Context 2 (from image): ...           │
                    │   Context 3 (from text): ...            │
                    │                                         │
                    │   Question: {user_question}             │
                    │                                         │
                    │   Answer:"                              │
                    └─────────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │              LLM                        │
                    │         (microsoft/phi-2)               │
                    │                                         │
                    │  Generates answer based on:             │
                    │  • Retrieved text contexts              │
                    │  • Image descriptions as text           │
                    │  • User question                        │
                    └─────────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │             ANSWER                      │
                    │                                         │
                    │  "The performance chart shows that      │
                    │   multimodal RAG achieves 92% accuracy, │
                    │   compared to 75% for text+images and   │
                    │   65% for text-only systems..."         │
                    └─────────────────────────────────────────┘


═══════════════════════════════════════════════════════════════════════════════════════
                              COMPONENT DETAILS
═══════════════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              MODELS USED                                             │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  IMAGE CLASSIFICATION                                                               │
│  ────────────────────                                                               │
│  Model: openai/clip-vit-base-patch32                                                │
│  Purpose: Zero-shot classify images as chart vs general                             │
│  How: Compares image embedding with text label embeddings                           │
│                                                                                     │
│  IMAGE CAPTIONING (General Images)                                                  │
│  ─────────────────────────────────                                                  │
│  Model: Salesforce/blip-image-captioning-large                                      │
│  Purpose: Generate natural language captions                                        │
│  Output: "A photograph of a person standing near..."                                │
│                                                                                     │
│  CHART UNDERSTANDING                                                                │
│  ───────────────────                                                                │
│  Model: Salesforce/blip-vqa-base                                                    │
│  Purpose: Extract information from charts via Q&A                                   │
│  Questions asked:                                                                   │
│    • "What type of chart is this?"                                                  │
│    • "What does this chart show?"                                                   │
│    • "What are the main trends or patterns?"                                        │
│                                                                                     │
│  TEXT EMBEDDINGS                                                                    │
│  ───────────────                                                                    │
│  Model: sentence-transformers/all-MiniLM-L6-v2                                      │
│  Dimension: 384                                                                     │
│  Purpose: Dense vector representations for semantic search                          │
│                                                                                     │
│  ANSWER GENERATION                                                                  │
│  ─────────────────                                                                  │
│  Model: microsoft/phi-2 (lightweight, for demo)                                     │
│  Purpose: Generate final answers from retrieved contexts                            │
│  Can be replaced with: GPT-4, Claude, Llama, etc.                                   │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────────┐
│                           DATA STRUCTURES                                            │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  TEXT BLOCK                              IMAGE METADATA                             │
│  ──────────                              ──────────────                             │
│  {                                       {                                          │
│    'page': 1,                              'page': 1,                               │
│    'text': "Full page text...",            'path': './images/p1_img1.png',          │
│    'type': 'text'                          'filename': 'p1_img1.png',               │
│  }                                         'type': 'image'                          │
│                                          }                                          │
│                                                                                     │
│  TEXT CHUNK                              IMAGE DESCRIPTION                          │
│  ──────────                              ─────────────────                          │
│  {                                       {                                          │
│    'text': "Chunk content...",             'path': './images/chart.png',            │
│    'chunk_id': 0,                          'type': 'chart',                         │
│    'type': 'text_chunk',                   'description': "This bar chart          │
│    'page': 1,                               shows performance comparison..."        │
│    'source': 'doc.pdf'                   }                                          │
│  }                                                                                  │
│                                                                                     │
│  QUERY RESULT                                                                       │
│  ────────────                                                                       │
│  {                                                                                  │
│    'question': "User question...",                                                  │
│    'retrieved_contexts': [                                                          │
│      {                                                                              │
│        'rank': 1,                                                                   │
│        'content': "Retrieved text...",                                              │
│        'metadata': {'type': 'image', 'image_path': '...'},                          │
│        'similarity': 0.89                                                           │
│      },                                                                             │
│      ...                                                                            │
│    ],                                                                               │
│    'sources': ['./images/chart.png', ...]                                           │
│  }                                                                                  │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. PDF Processor (`PDFProcessor`)
Extracts text and images from PDF documents using PyMuPDF.
- **Input**: PDF file path
- **Output**: List of text blocks + saved image files with metadata

### 2. Image Classifier (`ImageClassifier`)
Uses CLIP for zero-shot image classification.
- **Categories**: "chart/graph/plot" vs "general photograph"
- **Method**: Cosine similarity between image and text embeddings

### 3. Image Description Generator (`ImageDescriptionGenerator`)
Uses different models based on image type:
- **Charts**: BLIP-VQA with multiple questions
- **General**: BLIP captioning

### 4. Text Chunker (`TextChunker`)
Splits text into overlapping chunks for better retrieval.
- **Chunk size**: 512 words
- **Overlap**: 50 words

### 5. Embedding Model (`EmbeddingModel`)
Generates dense vector embeddings using SentenceTransformers.
- **Model**: all-MiniLM-L6-v2
- **Dimension**: 384

### 6. Vector Database (`VectorDatabase`)
Stores and retrieves embeddings using ChromaDB.
- **Storage**: Persistent on disk
- **Search**: Cosine similarity with HNSW index

### 7. LLM Answer Generator (`LLMAnswerGenerator`)
Generates answers from retrieved contexts.
- **Default**: microsoft/phi-2
- **Can replace with**: GPT-4, Claude, Llama

## Directory Structure

```
multimodal_rag/
├── data/                          # Input documents
├── output/
│   └── images/                    # Extracted images
├── vector_db/                     # ChromaDB persistent storage
├── multimodal_rag_pipeline.ipynb  # Main notebook
└── README_multimodal_pipeline.md  # This file
```

## Configuration

```python
class Config:
    # Paths
    DATA_DIR = "./data"
    OUTPUT_DIR = "./output"
    IMAGES_DIR = "./output/images"
    VECTOR_DB_PATH = "./vector_db"

    # Models
    IMAGE_CAPTION_MODEL = "Salesforce/blip-image-captioning-large"
    CHART_MODEL = "Salesforce/blip-vqa-base"
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL = "microsoft/phi-2"

    # Processing parameters
    CHUNK_SIZE = 512        # words per chunk
    CHUNK_OVERLAP = 50      # overlap between chunks
    TOP_K_RESULTS = 5       # number of results to retrieve
```

## Usage

### 1. Initialize Pipeline
```python
pipeline = MultimodalRAGPipeline()
```

### 2. Process a PDF
```python
stats = pipeline.process_pdf("path/to/document.pdf")
print(f"Processed: {stats}")
```

### 3. Query the System
```python
results = pipeline.query("What does the performance chart show?")
```

### 4. Generate Answer
```python
answer = pipeline.generate_answer(
    results['question'],
    results['retrieved_contexts']
)
print(answer)
```

### Complete Workflow
```python
questions = [
    "What is the main topic of this document?",
    "What does the chart on page 3 show?",
]
complete_rag_workflow("document.pdf", questions)
```

## Key Differences from Other Approaches

| Feature | This Pipeline | Hybrid Search | CLIP-based |
|---------|---------------|---------------|------------|
| Image handling | Converts to text descriptions | Page-aware selection | Direct image embeddings |
| Search method | Dense (SentenceTransformer) | KNN + BM25 | CLIP unified space |
| Chart support | VQA-based extraction | Caption heuristics | Visual similarity |
| Storage | ChromaDB (persistent) | FAISS (in-memory) | FAISS (in-memory) |
| LLM integration | Text-only context | Multimodal (GPT-4o) | Multimodal (GPT-4o) |

## Dependencies

```bash
pip install pymupdf pillow
pip install transformers torch torchvision
pip install sentence-transformers
pip install chromadb
pip install langchain langchain-community
pip install openai  # Optional
pip install datasets
```

## Limitations

1. **Image descriptions are text-only**: The LLM doesn't see actual images, only their descriptions
2. **Chart understanding is limited**: VQA models may not extract all data from complex charts
3. **No OCR**: Text embedded in images is not extracted
4. **Memory intensive**: Loading multiple models requires significant RAM/VRAM

## Extensions

1. **Add more modalities**: Video, audio, tables
2. **Use better models**: GPT-4V, DePlot for charts
3. **Implement re-ranking**: Cross-encoder for better retrieval
4. **Add guardrails**: NeMo Guardrails for safe responses
5. **Scale up**: GPU acceleration, distributed processing
6. **Add UI**: Gradio or Streamlit interface

## References

- [NVIDIA Blog: Multimodal RAG](https://developer.nvidia.com/blog/an-easy-introduction-to-multimodal-retrieval-augmented-generation/)
- [NeMo Retriever](https://build.nvidia.com/explore/retrieval)
- [NVIDIA Multimodal Examples](https://github.com/NVIDIA/GenerativeAIExamples/tree/main/experimental/multimodal_assistant)
