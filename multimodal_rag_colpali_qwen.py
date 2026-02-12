"""
Multimodal RAG System using ColPali (Document Retrieval) and Qwen2-VL (Vision Language Model)
Based on: https://huggingface.co/learn/cookbook/en/multimodal_rag_using_document_retrieval_and_vlms

This script implements a multimodal RAG system that:
1. Uses ColPali to retrieve relevant documents/images based on text queries
2. Uses Qwen2-VL to generate responses based on retrieved images and text
"""

import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from colpali import ColPaliProcessor, ColPaliRetriever
from PIL import Image
import os
from pathlib import Path
from typing import List, Dict, Optional
import json


class MultimodalRAG:
    """
    Multimodal RAG system combining ColPali document retrieval with Qwen2-VL generation.
    """
    
    def __init__(
        self,
        colpali_model_name: str = "illuin/colpali-base",
        qwen2vl_model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize the multimodal RAG system.
        
        Args:
            colpali_model_name: HuggingFace model name for ColPali retriever
            qwen2vl_model_name: HuggingFace model name for Qwen2-VL
            device: Device to run models on ('cuda' or 'cpu')
        """
        self.device = device
        print(f"🚀 Initializing Multimodal RAG on {device}...")
        
        # Initialize ColPali for document retrieval
        print("📚 Loading ColPali document retriever...")
        self.colpali_processor = ColPaliProcessor.from_pretrained(colpali_model_name)
        self.colpali_retriever = ColPaliRetriever.from_pretrained(
            colpali_model_name,
            processor=self.colpali_processor
        )
        self.colpali_retriever = self.colpali_retriever.to(device)
        
        # Initialize Qwen2-VL for vision-language generation
        print("👁️ Loading Qwen2-VL vision-language model...")
        self.vl_processor = AutoProcessor.from_pretrained(qwen2vl_model_name)
        self.vl_model = Qwen2VLForConditionalGeneration.from_pretrained(
            qwen2vl_model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map=device
        )
        
        print("✅ Multimodal RAG system initialized!")
    
    def load_documents(
        self,
        document_paths: List[str],
        image_paths: Optional[List[str]] = None
    ):
        """
        Load documents and images into the retrieval system.
        
        Args:
            document_paths: List of paths to document images (PDF pages, scanned docs, etc.)
            image_paths: Optional list of additional image paths
        """
        print(f"📄 Loading {len(document_paths)} documents...")
        
        all_images = []
        
        # Load document images
        for doc_path in document_paths:
            if os.path.exists(doc_path):
                try:
                    img = Image.open(doc_path).convert("RGB")
                    all_images.append(img)
                except Exception as e:
                    print(f"⚠️  Could not load {doc_path}: {e}")
        
        # Load additional images if provided
        if image_paths:
            for img_path in image_paths:
                if os.path.exists(img_path):
                    try:
                        img = Image.open(img_path).convert("RGB")
                        all_images.append(img)
                    except Exception as e:
                        print(f"⚠️  Could not load {img_path}: {e}")
        
        # Process and index documents with ColPali
        print("🔍 Indexing documents with ColPali...")
        try:
            # Try the standard indexing method
            self.colpali_retriever.index(
                images=all_images,
                texts=None,  # ColPali can work with images only
                processor=self.colpali_processor
            )
        except Exception as e:
            # Fallback: try alternative indexing method
            print(f"⚠️  Standard indexing failed, trying alternative method: {e}")
            try:
                # Alternative: process images first, then index
                processed = self.colpali_processor(images=all_images)
                self.colpali_retriever.index_images(processed)
            except Exception as e2:
                print(f"❌ Indexing failed: {e2}")
                raise
        
        self.all_images = all_images
        print(f"✅ Indexed {len(all_images)} documents/images")
    
    def get_grouped_images(self, search_results, all_images):
        """
        Group retrieved images from search results.
        
        Args:
            search_results: Results from ColPali search
            all_images: List of all loaded images
            
        Returns:
            List of retrieved images
        """
        grouped_images = []
        for result in search_results:
            if result.idx < len(all_images):
                grouped_images.append(all_images[result.idx])
        return grouped_images
    
    def process_vision_info(self, chat_template):
        """
        Process vision information from chat template.
        
        Args:
            chat_template: Chat template with image and text content
            
        Returns:
            Tuple of (image_inputs, video_inputs)
        """
        image_inputs = []
        video_inputs = []
        
        for message in chat_template:
            if "content" in message:
                for item in message["content"]:
                    if item.get("type") == "image":
                        image_inputs.append(item["image"])
        
        return image_inputs, video_inputs
    
    def answer_with_multimodal_rag(
        self,
        text_query: str,
        top_k: int = 3,
        max_new_tokens: int = 500
    ) -> str:
        """
        Answer a query using multimodal RAG.
        
        Args:
            text_query: User's text query
            top_k: Number of top documents to retrieve
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Generated answer text
        """
        print(f"\n🔍 Query: {text_query}")
        print(f"📊 Retrieving top {top_k} documents...")
        
        # Step 1: Retrieve relevant documents using ColPali
        results = self.colpali_retriever.search(text_query, k=top_k)
        
        # Step 2: Get grouped images from search results
        grouped_images = self.get_grouped_images(results, self.all_images)
        
        if not grouped_images:
            return "No relevant documents found for your query."
        
        print(f"✅ Retrieved {len(grouped_images)} relevant documents")
        
        # Step 3: Create chat template with images and query
        chat_template = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image} for image in grouped_images
                ] + [
                    {"type": "text", "text": text_query}
                ],
            }
        ]
        
        # Step 4: Process inputs for the vision-language model
        text = self.vl_processor.apply_chat_template(
            chat_template,
            tokenize=False,
            add_generation_prompt=True
        )
        
        image_inputs, video_inputs = self.process_vision_info(chat_template)
        
        inputs = self.vl_processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device)
        
        # Step 5: Generate response
        print("🤖 Generating response with Qwen2-VL...")
        with torch.no_grad():
            generated_ids = self.vl_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens
            )
        
        # Step 6: Decode the generated text
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_text = self.vl_processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )
        
        return output_text[0]


def main():
    """
    Example usage of the Multimodal RAG system.
    """
    # Initialize the RAG system
    rag_system = MultimodalRAG(
        colpali_model_name="illuin/colpali-base",
        qwen2vl_model_name="Qwen/Qwen2-VL-2B-Instruct",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    # Example: Load documents from a directory
    # Replace with your actual document/image paths
    document_dir = Path("./rag_workspace/processed_output/2510.12323v1/hybrid_auto/images")
    
    if document_dir.exists():
        # Get all image files
        document_paths = list(document_dir.glob("*.jpg"))[:20]  # Limit to first 20 for demo
        document_paths = [str(p) for p in document_paths]
        
        # Load documents
        rag_system.load_documents(document_paths)
        
        # Example queries
        queries = [
            "What is the architecture of RAG-Anything?",
            "Show me the experimental results",
            "What figures are shown in the paper?",
        ]
        
        # Answer queries
        for query in queries:
            print("\n" + "="*80)
            answer = rag_system.answer_with_multimodal_rag(
                text_query=query,
                top_k=3,
                max_new_tokens=500
            )
            print(f"\n💡 Answer:\n{answer}")
            print("="*80)
    else:
        print(f"⚠️  Document directory not found: {document_dir}")
        print("   Please update the document_dir path in the script")


if __name__ == "__main__":
    main()
