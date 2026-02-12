"""
Simple example script for using Multimodal RAG with ColPali and Qwen2-VL
"""

from multimodal_rag_colpali_qwen import MultimodalRAG
from pathlib import Path

def example_basic():
    """Basic example with your processed PDF images."""
    
    print("="*80)
    print("Multimodal RAG with ColPali + Qwen2-VL")
    print("="*80)
    
    # Initialize the system
    print("\n1. Initializing RAG system...")
    rag = MultimodalRAG(
        colpali_model_name="illuin/colpali-base",
        qwen2vl_model_name="Qwen/Qwen2-VL-2B-Instruct",
        device="cuda"  # Change to "cpu" if no GPU
    )
    
    # Load images from your processed PDF
    print("\n2. Loading documents...")
    images_dir = Path("./rag_workspace/processed_output/2510.12323v1/hybrid_auto/images")
    
    if not images_dir.exists():
        print(f"❌ Images directory not found: {images_dir}")
        print("   Please process a PDF first or update the path")
        return
    
    # Get image files (limit to first 20 for faster indexing)
    image_files = sorted(list(images_dir.glob("*.jpg")))[:20]
    image_paths = [str(p) for p in image_files]
    
    print(f"   Found {len(image_paths)} images")
    
    # Load documents
    rag.load_documents(image_paths)
    
    # Example queries
    queries = [
        "What is the architecture of RAG-Anything?",
        "Show me the experimental results and performance comparisons",
        "What figures and diagrams are in this paper?",
    ]
    
    # Answer each query
    print("\n3. Answering queries...")
    for i, query in enumerate(queries, 1):
        print(f"\n{'='*80}")
        print(f"Query {i}: {query}")
        print('='*80)
        
        try:
            answer = rag.answer_with_multimodal_rag(
                text_query=query,
                top_k=3,  # Retrieve top 3 most relevant images
                max_new_tokens=500
            )
            
            print(f"\n💡 Answer:\n{answer}")
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()


def example_custom_documents():
    """Example with custom document paths."""
    
    # Initialize
    rag = MultimodalRAG()
    
    # Specify your own document paths
    custom_documents = [
        "path/to/your/document1.jpg",
        "path/to/your/document2.png",
        # Add more paths here
    ]
    
    # Filter to only existing files
    existing_docs = [d for d in custom_documents if Path(d).exists()]
    
    if not existing_docs:
        print("❌ No valid document paths found")
        return
    
    # Load and query
    rag.load_documents(existing_docs)
    
    answer = rag.answer_with_multimodal_rag(
        text_query="What is shown in these documents?",
        top_k=2
    )
    
    print(answer)


if __name__ == "__main__":
    # Run the basic example
    example_basic()
    
    # Uncomment to try custom documents:
    # example_custom_documents()
