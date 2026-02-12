# Hybrid RAG Architecture - Mermaid Diagram

```mermaid
flowchart TD
    subgraph ingest["📄 Ingestion Phase"]
        pdfInput["PDF Document<br/>(84 pages, text + images)"]
        pdfParser["PDF Parser<br/>(PyMuPDF/fitz)"]
        pdfParser -->|page.get_text| pageTexts["Page Texts<br/>List[str]"]
        pdfParser -->|page.get_images| pageImages["Page Images<br/>List[List[Dict]]"]
    end

    subgraph textProc["📝 Text Processing"]
        textSplitter["RecursiveCharacterTextSplitter<br/>chunk_size=500<br/>chunk_overlap=100"]
        textChunks["Text Chunks<br/>List[Document]<br/>~245 chunks"]
        pageTexts --> textSplitter
        textSplitter --> textChunks
    end

    subgraph imgProc["🖼️ Image Processing"]
        captionExtract["Caption Extraction<br/>(Heuristic)"]
        imageStore["Image Store<br/>all_images: List[Dict]"]
        pageImages --> captionExtract
        captionExtract -->|"Figure/Fig./Diagram"| imageStore
    end

    subgraph denseIndex["🔍 Dense Indexing (KNN)"]
        openaiEmbed["OpenAI API<br/>text-embedding-3-small<br/>1536-dim, L2 normalized"]
        faissIndex["FAISS Index<br/>Vector Store<br/>KNN search"]
        textChunks --> openaiEmbed
        openaiEmbed --> faissIndex
    end

    subgraph sparseIndex["🔤 Sparse Indexing (BM25)"]
        tokenizer["Tokenizer<br/>whitespace split<br/>text.lower()"]
        bm25Index["BM25Okapi Index<br/>TF-IDF based<br/>term frequency"]
        textChunks --> tokenizer
        tokenizer --> bm25Index
    end

    subgraph queryTime["⚡ Query Time"]
        userQuery["User Query<br/>'how to format the card'"]
        
        subgraph knnRetrieval["KNN Retrieval"]
            embedQuery["Embed Query<br/>(OpenAI API)"]
            faissSearch["FAISS similarity_search<br/>_with_score()"]
            knnScores["KNN Scores<br/>(raw similarity)"]
            embedQuery --> faissSearch
            faissSearch --> knnScores
        end
        
        subgraph bm25Retrieval["BM25 Retrieval"]
            tokenizeQuery["Tokenize Query<br/>simple_tokenize()"]
            bm25Search["BM25 scoring<br/>get_scores()"]
            bm25Scores["BM25 Scores<br/>(raw TF-IDF)"]
            tokenizeQuery --> bm25Search
            bm25Search --> bm25Scores
        end
        
        userQuery --> embedQuery
        userQuery --> tokenizeQuery
        
        subgraph hybridFusion["Hybrid Fusion"]
            normalizeScores["Score Normalization<br/>Min-Max to [0,1]"]
            hybridScore["Hybrid Score<br/>α × KNN + (1-α) × BM25<br/>α = 0.5 (default)"]
            rankSelect["Rank & Select Top-K<br/>np.argsort()[::-1][:k]"]
            normalizeScores --> hybridScore
            hybridScore --> rankSelect
        end
        
        knnScores --> normalizeScores
        bm25Scores --> normalizeScores
        rankSelect --> topKText["Top-K Text Chunks<br/>text_hits: List[Document]"]
    end

    subgraph imgSelection["🖼️ Image Selection"]
        extractPages["Extract Relevant Pages<br/>get_relevant_pages()<br/>From text_hits"]
        selectImages["Page-Aware Image Selection<br/>select_images_from_pages()<br/>Iterate pages in relevance order"]
        selectedImages["Selected Images<br/>image_hits: List[Dict]"]
        topKText --> extractPages
        extractPages --> selectImages
        imageStore --> selectImages
        selectImages --> selectedImages
    end

    subgraph generation["💬 Answer Generation"]
        buildMessage["Multimodal Message Builder<br/>create_multimodal_message()"]
        gpt4o["GPT-4o<br/>(Multimodal Vision LLM)"]
        finalAnswer["Final Answer<br/>References figures/diagrams"]
        
        topKText --> buildMessage
        selectedImages --> buildMessage
        buildMessage --> gpt4o
        gpt4o --> finalAnswer
    end

    style pdfInput fill:#e1f5ff
    style userQuery fill:#fff4e1
    style finalAnswer fill:#e8f5e9
    style hybridScore fill:#f3e5f5
    style gpt4o fill:#fff9c4
```

## Detailed Component Flow

```mermaid
sequenceDiagram
    participant User
    participant PDFParser
    participant TextSplitter
    participant DenseIndex
    participant SparseIndex
    participant HybridRetriever
    participant ImageSelector
    participant MessageBuilder
    participant GPT4o

    User->>PDFParser: Load PDF
    PDFParser->>PDFParser: Extract text + images
    PDFParser->>TextSplitter: page_texts
    TextSplitter->>TextSplitter: Chunk text (500 chars, 100 overlap)
    TextSplitter->>DenseIndex: text_chunks
    TextSplitter->>SparseIndex: text_chunks
    DenseIndex->>DenseIndex: Embed with OpenAI
    DenseIndex->>DenseIndex: Build FAISS index
    SparseIndex->>SparseIndex: Tokenize + Build BM25

    User->>HybridRetriever: Query: "how to format card"
    HybridRetriever->>DenseIndex: KNN search
    DenseIndex-->>HybridRetriever: KNN scores
    HybridRetriever->>SparseIndex: BM25 search
    SparseIndex-->>HybridRetriever: BM25 scores
    HybridRetriever->>HybridRetriever: Normalize scores
    HybridRetriever->>HybridRetriever: Hybrid fusion (α=0.5)
    HybridRetriever->>HybridRetriever: Rank & select top-k
    HybridRetriever-->>User: top_k_text_chunks

    HybridRetriever->>ImageSelector: relevant_pages
    ImageSelector->>ImageSelector: Select images from pages
    ImageSelector-->>User: selected_images

    User->>MessageBuilder: text_hits + image_hits
    MessageBuilder->>MessageBuilder: Build multimodal content array
    MessageBuilder->>GPT4o: Send message with text + images
    GPT4o->>GPT4o: Analyze text + images
    GPT4o-->>User: Final answer
```

## Data Structures

```mermaid
classDiagram
    class TextDocument {
        +str page_content
        +dict metadata
        +int page
        +str type
        +str chunk_id
    }

    class ImageDocument {
        +str image_id
        +int page
        +bytes bytes
        +str format
        +str caption
        +str final_caption
    }

    class HybridScores {
        +list knn_scores
        +list bm25_scores
        +list knn_normalized
        +list bm25_normalized
        +list hybrid_scores
        +float alpha
    }

    class MultimodalMessage {
        +list content
        +dict text_blocks
        +dict image_blocks
        +str query
    }
```

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 500 | Characters per text chunk |
| `CHUNK_OVERLAP` | 100 | Overlap between consecutive chunks |
| `TOP_K_TEXT` | 5 | Number of text chunks to retrieve |
| `TOP_N_IMAGES` | 3 | Number of images to include |
| `HYBRID_ALPHA` | 0.5 | KNN weight (0=pure BM25, 1=pure KNN) |
