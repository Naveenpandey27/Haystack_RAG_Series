import os
from pathlib import Path
from haystack import Pipeline, Document
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.embedders import SentenceTransformersTextEmbedder, SentenceTransformersDocumentEmbedder
from haystack.components.writers import DocumentWriter
from haystack.components.preprocessors import DocumentSplitter, DocumentCleaner
from haystack.components.converters import TextFileToDocument
from haystack.components.builders.prompt_builder import PromptBuilder
from haystack.components.generators import OpenAIGenerator
from haystack.utils import Secret

# Set your Groq API key
# GROQ_API_KEY = "gsk_"
# os.environ["GROQ_API_KEY"] = GROQ_API_KEY


# Step 2: Build the Indexing Pipeline
print("\nBuilding Indexing Pipeline...")

document_store = InMemoryDocumentStore()
indexing_pipeline = Pipeline()

# Add components
indexing_pipeline.add_component("converter", TextFileToDocument())
indexing_pipeline.add_component("cleaner", DocumentCleaner())
indexing_pipeline.add_component(
    "splitter",
    DocumentSplitter(split_by="sentence", split_length=3, split_overlap=1)
)
indexing_pipeline.add_component(
    "embedder",
    SentenceTransformersDocumentEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
)
indexing_pipeline.add_component("writer", DocumentWriter(document_store=document_store))

# Connect components
indexing_pipeline.connect("converter", "cleaner")
indexing_pipeline.connect("cleaner", "splitter")
indexing_pipeline.connect("splitter", "embedder")
indexing_pipeline.connect("embedder", "writer")

# Run indexing
print("Loading documents from file and indexing...")
indexing_pipeline.run({
    "converter": {"sources": [Path("india_info.txt")]}
})

print(f"Indexed {document_store.count_documents()} document chunks")

# Step 3: Build the RAG Query Pipeline
print("\nBuilding RAG Query Pipeline...")

prompt_template = """
Answer the question based only on the following context. If you cannot answer the question with the given context, say "I don't have enough information to answer this question."

Context:
{% for doc in documents %}
{{ doc.content }}
{% endfor %}

Question: {{ question }}

Answer:
"""

rag_pipeline = Pipeline()

# Add components
rag_pipeline.add_component(
    "text_embedder",
    SentenceTransformersTextEmbedder(model="sentence-transformers/all-MiniLM-L6-v2")
)
rag_pipeline.add_component(
    "retriever",
    InMemoryEmbeddingRetriever(document_store=document_store, top_k=3)
)
rag_pipeline.add_component(
    "prompt_builder",
    PromptBuilder(
        template=prompt_template,
        required_variables=["documents", "question"]
    )
)
rag_pipeline.add_component(
    "llm",
    OpenAIGenerator(
        api_key=Secret.from_env_var("GROQ_API_KEY"),
        api_base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        generation_kwargs={"max_tokens": 512, "temperature": 0.1}
    )
)

# Connect components
rag_pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
rag_pipeline.connect("retriever.documents", "prompt_builder.documents")
rag_pipeline.connect("prompt_builder", "llm")

print("RAG Pipeline ready!")

# Step 4: Test with Questions
print("\n" + "="*70)
print("TESTING NAIVE RAG")
print("="*70)

test_questions = [
    "What is the capital of India?",
    "Which sports are popular in India?",
    "What are the official languages of India?",
    "Tell me about Indian cuisine",
    "What is India's GDP ranking?"  # This might fail - testing retrieval quality
]

for i, question in enumerate(test_questions, 1):
    print(f"\n{'─'*70}")
    print(f"Question {i}: {question}")
    print(f"{'─'*70}")

    result = rag_pipeline.run(
    {
        "text_embedder": {"text": question},
        "prompt_builder": {"question": question}
    },
    include_outputs_from=["retriever", "prompt_builder"]
)

    answer = result["llm"]["replies"][0]
    print(f"\nAnswer:\n{answer}")

    # Show retrieved chunks
    retrieved_docs = result["retriever"]["documents"]
    print(f"\nRetrieved Chunks ({len(retrieved_docs)}):")
    for idx, doc in enumerate(retrieved_docs, 1):
        print(f"\n  Chunk {idx} (Score: {doc.score:.4f}):")

print("\n" + "="*70)
print("Demo Complete!")
print("="*70)
