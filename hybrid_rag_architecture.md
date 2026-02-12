# Multimodal RAG with Hybrid Search - Complete Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                                  PDF DOCUMENT                                        │
│                        (eosrt3-eos1100d-bim2-c-en.pdf)                              │
│                              84 pages, text + images                                 │
└─────────────────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
                       ┌─────────────────────────────────────┐
                       │            PDF PARSER               │
                       │            (PyMuPDF/fitz)           │
                       │                                     │
                       │  • page.get_text() → text           │
                       │  • page.get_images() → images       │
                       └─────────────────────────────────────┘
                                         │
                    ┌────────────────────┴────────────────────┐
                    │                                         │
                    ▼                                         ▼
┌─────────────────────────────────────┐     ┌─────────────────────────────────────────┐
│          PAGE TEXTS                 │     │              PAGE IMAGES                 │
│         (List[str])                 │     │    (List[List[Dict[str, Any]]])         │
│                                     │     │                                         │
│  page_texts[0] = "Page 1 text..."   │     │  For each page, for each image:         │
│  page_texts[1] = "Page 2 text..."   │     │                                         │
│  ...                                │     │  ┌─────────────────────────────────┐    │
│  page_texts[83] = "Page 84 text..." │     │  │  image_id: "image_p0_i0"        │    │
│                                     │     │  │  page: 0                        │    │
│                                     │     │  │  bytes: <raw image bytes>       │    │
│                                     │     │  │  format: "png" / "jpeg"         │    │
│                                     │     │  │  caption: <extracted caption>   │    │
│                                     │     │  └─────────────────────────────────┘    │
└─────────────────────────────────────┘     └─────────────────────────────────────────┘
                    │                                         │
                    │                                         │
                    │                                         ▼
                    │                       ┌─────────────────────────────────────────┐
                    │                       │       CAPTION EXTRACTION                │
                    │                       │      (Heuristic-based)                  │
                    │                       │                                         │
                    │                       │  Scan page text for lines starting with:│
                    │                       │  • "Figure..."                          │
                    │                       │  • "Fig."                               │
                    │                       │  • "Diagram..."                         │
                    │                       │  • "Architecture..."                    │
                    │                       │                                         │
                    │                       │  If found → use as caption              │
                    │                       │  If not → "Image from page {N}"         │
                    │                       └─────────────────────────────────────────┘
                    │                                         │
                    │                                         ▼
                    │                       ┌─────────────────────────────────────────┐
                    │                       │         IMAGE STORE                     │
                    │                       │    all_images: List[Dict]               │
                    │                       │                                         │
                    │                       │  Each image has:                        │
                    │                       │  • image_id     (unique identifier)     │
                    │                       │  • page         (source page number)    │
                    │                       │  • bytes        (raw image data)        │
                    │                       │  • format       (png/jpeg/etc)          │
                    │                       │  • caption      (extracted caption)     │
                    │                       │  • final_caption (caption or fallback)  │
                    │                       └─────────────────────────────────────────┘
                    │                                         │
                    ▼                                         │
┌─────────────────────────────────────┐                       │
│   RecursiveCharacterTextSplitter    │                       │
│                                     │                       │
│   chunk_size = 500 characters       │                       │
│   chunk_overlap = 100 characters    │                       │
│                                     │                       │
│   Splits on: ["\n\n", "\n", " ", ""]│                       │
│   (tries larger separators first)   │                       │
└─────────────────────────────────────┘                       │
                    │                                         │
                    ▼                                         │
┌─────────────────────────────────────┐                       │
│         TEXT CHUNKS                 │                       │
│     text_docs: List[Document]       │                       │
│                                     │                       │
│  Each chunk has:                    │                       │
│  • page_content: "chunk text..."    │                       │
│  • metadata:                        │                       │
│      - page: 0-83                   │                       │
│      - type: "text"                 │                       │
│      - chunk_id: "text_p0_c0"       │                       │
│                                     │                       │
│  Total: ~245 chunks                 │                       │
└─────────────────────────────────────┘                       │
                    │                                         │
       ┌────────────┴────────────┐                            │
       │                         │                            │
       ▼                         ▼                            │
┌─────────────────────┐  ┌─────────────────────┐              │
│   DENSE INDEXING    │  │  SPARSE INDEXING    │              │
│                     │  │                     │              │
│  ┌───────────────┐  │  │  ┌───────────────┐  │              │
│  │ OpenAI API    │  │  │  │ Tokenizer     │  │              │
│  │ text-embedding│  │  │  │ (whitespace)  │  │              │
│  │ -3-small      │  │  │  │               │  │              │
│  │               │  │  │  │ text.lower()  │  │              │
│  │ 1536-dim      │  │  │  │ .split()      │  │              │
│  │ L2 normalized │  │  │  │               │  │              │
│  └───────────────┘  │  │  └───────────────┘  │              │
│         │           │  │         │           │              │
│         ▼           │  │         ▼           │              │
│  ┌───────────────┐  │  │  ┌───────────────┐  │              │
│  │    FAISS      │  │  │  │  BM25Okapi    │  │              │
│  │    Index      │  │  │  │    Index      │  │              │
│  │               │  │  │  │               │  │              │
│  │  Vector Store │  │  │  │  TF-IDF based │  │              │
│  │  (KNN search) │  │  │  │  term freq    │  │              │
│  └───────────────┘  │  │  └───────────────┘  │              │
└─────────────────────┘  └─────────────────────┘              │
          │                         │                         │
          └────────────┬────────────┘                         │
                       │                                      │
═══════════════════════════════════════════════════════════════════════════════════════
                       │         QUERY TIME                   │
                       │                                      │
                       ▼                                      │
         ┌─────────────────────────────┐                      │
         │        USER QUERY           │                      │
         │   "how to format the card"  │                      │
         └─────────────────────────────┘                      │
                       │                                      │
         ┌─────────────┴─────────────┐                        │
         │                           │                        │
         ▼                           ▼                        │
┌─────────────────────┐    ┌─────────────────────┐            │
│   KNN RETRIEVAL     │    │   BM25 RETRIEVAL    │            │
│                     │    │                     │            │
│ 1. Embed query      │    │ 1. Tokenize query   │            │
│    (OpenAI API)     │    │    simple_tokenize()│            │
│                     │    │                     │            │
│ 2. FAISS search     │    │ 2. BM25 scoring     │            │
│    similarity_search│    │    get_scores()     │            │
│    _with_score()    │    │                     │            │
│                     │    │ 3. Score all docs   │            │
│ 3. Get (doc, dist)  │    │    based on term    │            │
│    for all docs     │    │    frequency        │            │
│                     │    │                     │            │
│ 4. Convert distance │    │                     │            │
│    to similarity:   │    │                     │            │
│    1/(1+distance)   │    │                     │            │
└─────────────────────┘    └─────────────────────┘            │
         │                           │                        │
         ▼                           ▼                        │
┌─────────────────────┐    ┌─────────────────────┐            │
│   KNN Scores        │    │   BM25 Scores       │            │
│   (raw similarity)  │    │   (raw TF-IDF)      │            │
└─────────────────────┘    └─────────────────────┘            │
         │                           │                        │
         └─────────────┬─────────────┘                        │
                       ▼                                      │
         ┌─────────────────────────────────┐                  │
         │     SCORE NORMALIZATION         │                  │
         │                                 │                  │
         │  Min-Max scaling to [0, 1]:     │                  │
         │                                 │                  │
         │  norm = (score - min) / (max - min)                │
         │                                 │                  │
         │  knn_norm[i] ∈ [0, 1]          │                  │
         │  bm25_norm[i] ∈ [0, 1]         │                  │
         └─────────────────────────────────┘                  │
                       │                                      │
                       ▼                                      │
         ┌─────────────────────────────────┐                  │
         │        HYBRID FUSION            │                  │
         │                                 │                  │
         │  hybrid_score[i] =              │                  │
         │    α × knn_norm[i] +            │                  │
         │    (1-α) × bm25_norm[i]         │                  │
         │                                 │                  │
         │  ┌─────────────────────────┐    │                  │
         │  │ α (alpha) parameter:    │    │                  │
         │  │                         │    │                  │
         │  │ α = 1.0 → Pure KNN      │    │                  │
         │  │ α = 0.5 → Balanced      │    │                  │
         │  │ α = 0.0 → Pure BM25     │    │                  │
         │  │                         │    │                  │
         │  │ Default: α = 0.5        │    │                  │
         │  └─────────────────────────┘    │                  │
         └─────────────────────────────────┘                  │
                       │                                      │
                       ▼                                      │
         ┌─────────────────────────────────┐                  │
         │     RANK AND SELECT TOP-K       │                  │
         │                                 │                  │
         │  np.argsort(hybrid_scores)[::-1][:k]               │
         │                                 │                  │
         │  Returns: top 5 text chunks     │                  │
         │  (sorted by hybrid score)       │                  │
         └─────────────────────────────────┘                  │
                       │                                      │
                       ▼                                      │
         ┌─────────────────────────────────┐                  │
         │      TOP-K TEXT CHUNKS          │                  │
         │      text_hits: List[Document]  │                  │
         │                                 │                  │
         │  [0] Page 12, score: 0.95       │                  │
         │  [1] Page 12, score: 0.87       │                  │
         │  [2] Page 45, score: 0.82       │                  │
         │  [3] Page 45, score: 0.78       │                  │
         │  [4] Page 3,  score: 0.71       │                  │
         └─────────────────────────────────┘                  │
                       │                                      │
                       ▼                                      │
         ┌─────────────────────────────────┐                  │
         │    EXTRACT RELEVANT PAGES       │                  │
         │    get_relevant_pages()         │                  │
         │                                 │                  │
         │  From text_hits, extract unique │                  │
         │  page numbers in order:         │                  │
         │                                 │                  │
         │  relevant_pages = [12, 45, 3]   │                  │
         └─────────────────────────────────┘                  │
                       │                                      │
                       ▼                                      │
         ┌─────────────────────────────────┐                  │
         │    PAGE-AWARE IMAGE SELECTION   │◄─────────────────┘
         │    select_images_from_pages()   │
         │                                 │
         │  For each page in relevant_pages:                  │
         │    Get images from page_images[page]               │
         │    Add to selected list                            │
         │    Stop when n_images reached                      │
         │                                 │
         │  ┌─────────────────────────┐    │
         │  │ Selection Logic:        │    │
         │  │                         │    │
         │  │ 1. Iterate pages in     │    │
         │  │    relevance order      │    │
         │  │    (from text retrieval)│    │
         │  │                         │    │
         │  │ 2. For each page, add   │    │
         │  │    all images on that   │    │
         │  │    page                 │    │
         │  │                         │    │
         │  │ 3. Stop at n_images (3) │    │
         │  └─────────────────────────┘    │
         └─────────────────────────────────┘
                       │
                       ▼
         ┌─────────────────────────────────┐
         │      SELECTED IMAGES            │
         │      image_hits: List[Dict]     │
         │                                 │
         │  [0] image_p12_i0               │
         │      page: 12                   │
         │      caption: "Figure 1..."     │
         │      bytes: <image data>        │
         │                                 │
         │  [1] image_p12_i1               │
         │      page: 12                   │
         │      caption: "Image from p13"  │
         │      bytes: <image data>        │
         │                                 │
         │  [2] image_p45_i0               │
         │      page: 45                   │
         │      caption: "Diagram..."      │
         │      bytes: <image data>        │
         └─────────────────────────────────┘
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
┌─────────────────┐         ┌─────────────────────────────────┐
│  DISPLAY        │         │   MULTIMODAL MESSAGE BUILDER    │
│  (Notebook)     │         │   create_multimodal_message()   │
│                 │         │                                 │
│ Shows user:     │         │  Builds OpenAI content array:   │
│ • Text chunks   │         │                                 │
│ • Images (PIL)  │         │  [                              │
│ • Captions      │         │    {type: "text",               │
│ • Page numbers  │         │     text: "Question: ...        │
│                 │         │            Context: ...         │
└─────────────────┘         │            [1] Page 12: ...     │
                            │            [2] Page 12: ..."}   │
                            │                                 │
                            │    {type: "text",               │
                            │     text: "Image [1] from       │
                            │            page 13: Figure 1"}  │
                            │                                 │
                            │    {type: "image_url",          │
                            │     image_url: {                │
                            │       url: "data:image/png;     │
                            │            base64,<b64data>"    │
                            │     }}                          │
                            │                                 │
                            │    ... more images ...          │
                            │                                 │
                            │    {type: "text",               │
                            │     text: "Using the text and   │
                            │            images above..."}    │
                            │  ]                              │
                            └─────────────────────────────────┘
                                          │
                                          ▼
                            ┌─────────────────────────────────┐
                            │           GPT-4o                │
                            │     (Multimodal Vision LLM)     │
                            │                                 │
                            │  • Understands text context     │
                            │  • Sees and analyzes images     │
                            │  • References figures/diagrams  │
                            │  • Generates comprehensive      │
                            │    answer                       │
                            └─────────────────────────────────┘
                                          │
                                          ▼
                            ┌─────────────────────────────────┐
                            │           ANSWER                │
                            │                                 │
                            │  "To format the card, follow    │
                            │   these steps as shown in       │
                            │   Figure 1 on page 13:          │
                            │   1. Press MENU button          │
                            │   2. Navigate to Setup menu     │
                            │   3. Select Format...           │
                            │   ..."                          │
                            └─────────────────────────────────┘


═══════════════════════════════════════════════════════════════════════════════════════
                              DATA STRUCTURES
═══════════════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────────────────────┐
│  TEXT DOCUMENT (LangChain Document)                                                  │
│  ─────────────────────────────────────                                              │
│  {                                                                                   │
│    page_content: "To format the card, press the MENU button and select...",        │
│    metadata: {                                                                       │
│      page: 12,                                                                       │
│      type: "text",                                                                   │
│      chunk_id: "text_p12_c3"                                                        │
│    }                                                                                 │
│  }                                                                                   │
└─────────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────────┐
│  IMAGE DOCUMENT (Dict)                                                               │
│  ─────────────────────────────                                                      │
│  {                                                                                   │
│    image_id: "image_p12_i0",           # Unique identifier                          │
│    page: 12,                            # Source page (0-indexed)                   │
│    bytes: b'\x89PNG\r\n...',           # Raw image bytes                           │
│    format: "png",                       # Image format (png/jpeg/etc)              │
│    caption: "Figure 1: Menu screen",   # Extracted caption (may be empty)          │
│    final_caption: "Figure 1: Menu..."  # Caption or fallback "Image from page N"   │
│  }                                                                                   │
└─────────────────────────────────────────────────────────────────────────────────────┘


═══════════════════════════════════════════════════════════════════════════════════════
                              KEY COMPONENTS SUMMARY
═══════════════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────────────────────┐
│                                                                                     │
│  INDEXING PHASE (runs once)                                                         │
│  ──────────────────────────                                                         │
│  1. PDF → Text + Images (PyMuPDF)                                                   │
│  2. Text → Chunks (RecursiveCharacterTextSplitter)                                  │
│  3. Chunks → Dense Index (OpenAI embeddings + FAISS)                                │
│  4. Chunks → Sparse Index (Tokenize + BM25Okapi)                                    │
│  5. Images → Store with page mapping + heuristic captions                           │
│                                                                                     │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  RETRIEVAL PHASE (per query)                                                        │
│  ──────────────────────────                                                         │
│  1. Query → KNN scores (FAISS similarity search)                                    │
│  2. Query → BM25 scores (keyword matching)                                          │
│  3. Normalize both score sets to [0, 1]                                             │
│  4. Hybrid fusion: α×KNN + (1-α)×BM25                                               │
│  5. Return top-k text chunks                                                        │
│                                                                                     │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  IMAGE SELECTION (per query)                                                        │
│  ────────────────────────────                                                       │
│  1. Extract page numbers from top text chunks                                       │
│  2. Select images from those pages (in relevance order)                             │
│  3. Include caption for each image                                                  │
│  4. No separate image embedding/search - purely page-based                          │
│                                                                                     │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  CAPTIONING APPROACH                                                                │
│  ───────────────────                                                                │
│  • Heuristic-based (NOT using vision model)                                         │
│  • Scans page text for lines starting with:                                         │
│    - "Figure", "Fig.", "Diagram", "Architecture"                                    │
│  • Uses first matching line as caption                                              │
│  • Fallback: "Image from page {N}"                                                  │
│  • Caption included in GPT-4o prompt for context                                    │
│                                                                                     │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  GENERATION PHASE                                                                   │
│  ────────────────                                                                   │
│  1. Build multimodal message with text + base64 images                              │
│  2. Send to GPT-4o (vision-capable)                                                 │
│  3. GPT-4o analyzes both text and images                                            │
│  4. Returns answer referencing relevant figures                                     │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘


═══════════════════════════════════════════════════════════════════════════════════════
                              HYBRID SEARCH BENEFITS
═══════════════════════════════════════════════════════════════════════════════════════

┌──────────────────────────┬──────────────────────────┬────────────────────────────────┐
│       KNN (Dense)        │      BM25 (Sparse)       │          HYBRID                │
├──────────────────────────┼──────────────────────────┼────────────────────────────────┤
│ ✓ Semantic similarity    │ ✓ Exact keyword match    │ ✓ Best of both worlds          │
│ ✓ Handles paraphrases    │ ✓ Fast, no API calls     │ ✓ Robust to query variation    │
│ ✓ "format card" matches  │ ✓ "MENU" finds "MENU"    │ ✓ Tunable via alpha            │
│   "initialize storage"   │   exactly                │ ✓ Catches edge cases           │
│ ✗ May miss exact terms   │ ✗ Misses synonyms        │                                │
│ ✗ Requires API calls     │ ✗ No semantic understanding                               │
└──────────────────────────┴──────────────────────────┴────────────────────────────────┘
```

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 500 | Characters per text chunk |
| `CHUNK_OVERLAP` | 100 | Overlap between consecutive chunks |
| `TOP_K_TEXT` | 5 | Number of text chunks to retrieve |
| `TOP_N_IMAGES` | 3 | Number of images to include |
| `HYBRID_ALPHA` | 0.5 | KNN weight (0=pure BM25, 1=pure KNN) |

## Image Handling Summary

1. **Extraction**: PyMuPDF extracts raw image bytes + format from PDF
2. **Captioning**: Heuristic scan for "Figure/Fig./Diagram" lines in page text
3. **Storage**: Images stored with page association (not embedded separately)
4. **Selection**: Page-aware - images from pages with top text matches
5. **Encoding**: Base64 for inclusion in GPT-4o multimodal message
6. **Analysis**: GPT-4o vision capability interprets image content
