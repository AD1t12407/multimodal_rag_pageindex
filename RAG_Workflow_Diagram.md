# Multimodal RAG-Anything Workflow Diagram

```mermaid
graph TB
    Start([User Uploads PDF with Images]) --> CheckFormat{Document Format?}
    
    CheckFormat -->|PDF| DirectPDF[PDF Document]
    CheckFormat -->|Markdown| ConvertMD[Convert MD to PDF]
    CheckFormat -->|Office| ConvertOffice[Convert via LibreOffice]
    
    ConvertMD --> DirectPDF
    ConvertOffice --> DirectPDF
    
    DirectPDF --> MinerU[MinerU Parser]
    
    MinerU --> Extract[Extract Multimodal Content]
    
    Extract --> TextExtract[Extract Text Chunks]
    Extract --> ImageExtract[Extract Images]
    Extract --> TableExtract[Extract Tables]
    Extract --> EquationExtract[Extract Equations]
    
    TextExtract --> TextChunks[Text Chunks with Context]
    ImageExtract --> ImageFiles[Image Files Saved]
    TableExtract --> TableData[Table Structures]
    EquationExtract --> EquationData[LaTeX Equations]
    
    TextChunks --> LightRAG[LightRAG Processing]
    
    LightRAG --> EntityExtract[Extract Entities]
    LightRAG --> RelationExtract[Extract Relations]
    LightRAG --> TextEmbed[Generate Text Embeddings]
    
    EntityExtract --> KnowledgeGraph[Knowledge Graph]
    RelationExtract --> KnowledgeGraph
    
    ImageFiles --> VisionProcess[Vision Model Processing]
    TableData --> VisionProcess
    EquationData --> VisionProcess
    
    VisionProcess --> ImageDesc[Generate Image Descriptions]
    VisionProcess --> TableDesc[Generate Table Descriptions]
    VisionProcess --> EquationDesc[Generate Equation Descriptions]
    
    ImageDesc --> MultimodalEmbed[Generate Multimodal Embeddings]
    TableDesc --> MultimodalEmbed
    EquationDesc --> MultimodalEmbed
    TextEmbed --> MultimodalEmbed
    
    MultimodalEmbed --> VectorDB[(Vector Database)]
    KnowledgeGraph --> GraphDB[(Knowledge Graph DB)]
    
    VectorDB --> QueryReady[Knowledge Base Ready]
    GraphDB --> QueryReady
    
    QueryReady --> UserQuery([User Query])
    
    UserQuery --> QueryProcess[Query Processing]
    
    QueryProcess --> KeywordExtract[Extract Keywords]
    KeywordExtract --> GraphSearch[Search Knowledge Graph]
    KeywordExtract --> VectorSearch[Vector Similarity Search]
    
    GraphSearch --> GraphResults[Entity & Relation Results]
    VectorSearch --> VectorResults[Similar Chunks]
    
    GraphResults --> Merge[Merge Results]
    VectorResults --> Merge
    
    Merge --> ContextBuild[Build Context]
    ContextBuild --> LLMGenerate[LLM Generation]
    
    LLMGenerate --> Response([Generated Response])
    
    style Start fill:#e1f5ff
    style Response fill:#d4edda
    style VectorDB fill:#fff3cd
    style GraphDB fill:#fff3cd
    style MinerU fill:#f8d7da
    style VisionProcess fill:#d1ecf1
    style LLMGenerate fill:#d1ecf1
```

## Detailed Processing Pipeline

```mermaid
sequenceDiagram
    participant User
    participant RAGAnything
    participant MinerU
    participant LightRAG
    participant VisionModel
    participant EmbeddingModel
    participant VectorDB
    participant KnowledgeGraph
    
    User->>RAGAnything: Upload PDF with Images
    RAGAnything->>MinerU: Parse PDF Document
    
    MinerU->>MinerU: Extract Text Chunks
    MinerU->>MinerU: Extract Images (save to disk)
    MinerU->>MinerU: Extract Tables (structure preserved)
    MinerU->>MinerU: Extract Equations (LaTeX)
    
    MinerU->>RAGAnything: Return Content List
    
    RAGAnything->>LightRAG: Process Text Chunks
    
    loop For each text chunk
        LightRAG->>EmbeddingModel: Generate embeddings
        EmbeddingModel->>VectorDB: Store embeddings
        LightRAG->>LightRAG: Extract entities & relations
        LightRAG->>KnowledgeGraph: Store in graph
    end
    
    RAGAnything->>VisionModel: Process Images
    VisionModel->>VisionModel: Generate descriptions
    VisionModel->>EmbeddingModel: Embed descriptions
    EmbeddingModel->>VectorDB: Store multimodal embeddings
    
    RAGAnything->>VisionModel: Process Tables
    VisionModel->>VisionModel: Generate table descriptions
    VisionModel->>EmbeddingModel: Embed descriptions
    EmbeddingModel->>VectorDB: Store embeddings
    
    User->>RAGAnything: Query Question
    RAGAnything->>VectorDB: Vector similarity search
    RAGAnything->>KnowledgeGraph: Graph-based search
    VectorDB->>RAGAnything: Return relevant chunks
    KnowledgeGraph->>RAGAnything: Return entities/relations
    RAGAnything->>RAGAnything: Merge & rank results
    RAGAnything->>RAGAnything: Generate answer with LLM
    RAGAnything->>User: Return response
```

## Image Processing Details

```mermaid
graph LR
    PDF[PDF with Images] --> MinerU[MinerU Parser]
    
    MinerU --> ImageDetect[Image Detection]
    ImageDetect --> ImageExtract[Extract Images]
    ImageExtract --> ImageSave[Save Images to Disk]
    
    ImageSave --> ImageProcessor[Image Processor]
    ImageProcessor --> ContextExtract[Extract Context]
    ContextExtract --> VisionPrompt[Build Vision Prompt]
    
    VisionPrompt --> VisionAPI[Vision Model API]
    VisionAPI --> ImageDesc[Image Description]
    
    ImageDesc --> EmbedDesc[Embed Description]
    EmbedDesc --> Store[Store in Vector DB]
    
    Store --> Query[Query Time]
    Query --> Retrieve[Retrieve Relevant Images]
    Retrieve --> Answer[Include in Answer]
    
    style PDF fill:#e1f5ff
    style VisionAPI fill:#d1ecf1
    style Store fill:#fff3cd
    style Answer fill:#d4edda
```
