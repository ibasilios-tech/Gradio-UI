import gradio as gr
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import torch
import requests
import json
import warnings
warnings.filterwarnings('ignore')

# RAG imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from langchain.llms.base import LLM
from langchain_community.embeddings import SentenceTransformerEmbeddings
import subprocess
import os
import tempfile

sentiment_pipeline = None
text_generator = None
embedder = None
zero_shot_classifier = None

def get_sentiment_pipeline():
    global sentiment_pipeline
    if sentiment_pipeline is None:
        sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    return sentiment_pipeline

def get_text_generator():
    global text_generator
    if text_generator is None:
        text_generator = pipeline("text-generation", model="gpt2")
    return text_generator

def get_embedder():
    global embedder
    if embedder is None:
        embedder = SentenceTransformer('all-MiniLM-L6-v2')
    return embedder

def get_zero_shot_classifier():
    global zero_shot_classifier
    if zero_shot_classifier is None:
        zero_shot_classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    return zero_shot_classifier

# ============= RAG IMPLEMENTATION =============
class OllamaLLM(LLM):
    """LangChain LLM wrapper for local Ollama."""
    model: str = "mistral"
    temperature: float = 0.7
    max_tokens: int = 256
    server_url: str = None

    @property
    def _identifying_params(self):
        return {"model": self.model, "temperature": self.temperature}

    @property
    def _llm_type(self):
        return "ollama"

    def _call(self, prompt: str, stop=None, run_manager=None, **kwargs) -> str:
        if self.server_url:
            return self._call_rest(prompt)
        return self._call_cli(prompt)

    def _call_rest(self, prompt: str) -> str:
        url = f"{self.server_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "response" in data:
                return data["response"]
            return json.dumps(data)
        except Exception as e:
            return f"Error calling Ollama: {e}"

    def _call_cli(self, prompt: str) -> str:
        cmd = ["ollama", "run", self.model, prompt]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            if result.returncode == 0:
                return result.stdout.strip()
            return f"Ollama error: {result.stderr.strip()}"
        except Exception as e:
            return f"Error: {e}"

def get_rag_llm():
    """Get LLM for RAG - tries Ollama first, falls back to HuggingFace."""
    use_ollama = os.environ.get("USE_OLLAMA", "0") == "1"

    if use_ollama:
        try:
            # Test if Ollama is available
            result = subprocess.run(["ollama", "--version"], capture_output=True, timeout=5)
            if result.returncode == 0:
                model = os.environ.get("OLLAMA_MODEL", "mistral")
                return OllamaLLM(model=model)
        except:
            pass

    # Fallback: HuggingFace with distilgpt2 (smaller, faster)
    gen_pipeline = pipeline(
        "text-generation",
        model="distilgpt2",
        max_new_tokens=256,
        temperature=0.5,
    )
    return HuggingFacePipeline(pipeline=gen_pipeline)

def get_embeddings():
    """Get embedding model for RAG."""
    return SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

def load_pdf(file_path):
    """Load PDF document."""
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return documents
    except Exception as e:
        raise Exception(f"Error loading PDF: {str(e)}")

def process_pdf_for_rag(documents):
    """Split documents into chunks for RAG."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

def create_vector_store(chunks):
    """Create vector store from chunks."""
    embeddings = get_embeddings()
    vectordb = Chroma.from_documents(chunks, embeddings)
    return vectordb

def rag_search(pdf_file, query):
    """
    RAG Search: Load PDF, create embeddings, retrieve relevant chunks, and generate answer.

    Process:
    1. Load PDF and split into chunks
    2. Create embeddings for each chunk
    3. Find most similar chunks to query (semantic search)
    4. Pass chunks to LLM for answer generation
    """
    if pdf_file is None:
        return "Please upload a PDF file first."

    if not query.strip():
        return "Please enter a query."

    try:
        # Step 1: Load and process PDF
        documents = load_pdf(pdf_file)
        chunks = process_pdf_for_rag(documents)

        if not chunks:
            return "PDF loaded but no text content found."

        # Step 2: Create vector store (embeddings)
        vectordb = create_vector_store(chunks)
        retriever = vectordb.as_retriever(search_kwargs={"k": 3})  # Retrieve top 3 chunks

        # Step 3: Create RAG chain
        llm = get_rag_llm()
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=False,
            verbose=False
        )

        # Step 4: Get answer
        answer = qa_chain.run(query)
        return answer

    except Exception as e:
        return f"Error: {str(e)}"

# ============= SIMPLE ANALYSIS FUNCTIONS =============
def analyze_sentiment(text):
    """Analyze sentiment of input text"""
    if not text.strip():
        return "Please enter some text"
    result = get_sentiment_pipeline()(text[:512])  # Limit to 512 tokens
    return f"Sentiment: {result[0]['label']}\nConfidence: {result[0]['score']:.2%}"

def generate_text(text, max_tokens=50):
    """Generate text continuation"""
    if not text.strip():
        return "Please enter some text"
    result = get_text_generator()(text[:100], max_length=max_tokens, num_return_sequences=1)
    return result[0]['generated_text']

def get_text_embeddings(text):
    """Get embeddings for text"""
    if not text.strip():
        return "Please enter some text"
    embedding = get_embedder().encode(text)
    return f"Embedding generated with {len(embedding)} dimensions\nFirst 10 values: {embedding[:10].round(4)}"

def classify_text(text, candidate_labels):
    """Classify text into categories"""
    if not text.strip() or not candidate_labels.strip():
        return "Please enter text and at least one label"
    labels = [label.strip() for label in candidate_labels.split(',')]
    result = get_zero_shot_classifier()(text[:512], labels)
    output = "Classification Results:\n"
    for label, score in zip(result['labels'], result['scores']):
        output += f"{label}: {score:.2%}\n"
    return output.strip()

def add_numbers(num1, num2):
    """Simple calculator"""
    return num1 + num2

# Create Gradio interface with multiple tabs
with gr.Blocks(title="Open-Source AI Demo") as demo:
    gr.Markdown("# Open-Source AI Models with Gradio")
    gr.Markdown("Powered by Hugging Face transformers, Sentence Transformers, LangChain, and RAG")

    with gr.Tabs():
        # Tab 0: RAG Q&A (Document Search)
        with gr.Tab("📄 RAG Q&A (PDF Search)"):
            gr.Markdown("""
            ### Retrieval-Augmented Generation (RAG)
            **How it works:**
            1. Upload a PDF document
            2. The system converts text into semantic embeddings
            3. Your query is also converted to embeddings
            4. Similar chunks are retrieved (semantic search)
            5. An LLM generates answers based on retrieved context

            **Benefits:**
            - Answers are grounded in your document
            - No hallucinations from queries outside the document
            - Faster than fine-tuning
            """)
            with gr.Row():
                rag_pdf = gr.File(label="📤 Upload PDF", file_count="single", file_types=['.pdf'], type="filepath")
                rag_query = gr.Textbox(label="❓ Your Question", placeholder="Ask anything about the PDF...", lines=3)
            rag_output = gr.Textbox(label="💡 Answer", lines=5)
            rag_btn = gr.Button("🔍 Search & Answer")
            rag_btn.click(rag_search, inputs=[rag_pdf, rag_query], outputs=rag_output)

        # Tab 1: Sentiment Analysis
        with gr.Tab("😊 Sentiment Analysis"):
            with gr.Row():
                sentiment_input = gr.Textbox(label="Enter text", placeholder="Type something to analyze...")
                sentiment_output = gr.Textbox(label="Result")
            sentiment_btn = gr.Button("Analyze")
            sentiment_btn.click(analyze_sentiment, inputs=sentiment_input, outputs=sentiment_output)

        # Tab 2: Text Generation
        with gr.Tab("✍️ Text Generation"):
            with gr.Row():
                gen_input = gr.Textbox(label="Enter text prompt", placeholder="Start typing...", lines=2)
            with gr.Row():
                max_tokens = gr.Slider(10, 150, value=50, label="Max tokens")
            gen_output = gr.Textbox(label="Generated Text", lines=3)
            gen_btn = gr.Button("Generate")
            gen_btn.click(generate_text, inputs=[gen_input, max_tokens], outputs=gen_output)

        # Tab 3: Text Embeddings
        with gr.Tab("🔢 Text Embeddings"):
            with gr.Row():
                embed_input = gr.Textbox(label="Enter text", placeholder="Text for embedding...")
                embed_output = gr.Textbox(label="Embedding Info")
            embed_btn = gr.Button("Generate Embedding")
            embed_btn.click(get_text_embeddings, inputs=embed_input, outputs=embed_output)

        # Tab 4: Zero-shot Classification
        with gr.Tab("🏷️ Text Classification"):
            with gr.Row():
                classify_input = gr.Textbox(label="Enter text", placeholder="Text to classify...", lines=2)
                labels_input = gr.Textbox(label="Labels (comma-separated)", placeholder="e.g., positive, negative, neutral")
            classify_output = gr.Textbox(label="Classification Results", lines=4)
            classify_btn = gr.Button("Classify")
            classify_btn.click(classify_text, inputs=[classify_input, labels_input], outputs=classify_output)

        # Tab 5: Simple Calculator
        with gr.Tab("🧮 Calculator"):
            with gr.Row():
                num1_input = gr.Number(label="Number 1")
                num2_input = gr.Number(label="Number 2")
            calc_output = gr.Number(label="Result")
            calc_btn = gr.Button("Add")
            calc_btn.click(add_numbers, inputs=[num1_input, num2_input], outputs=calc_output)

# Launch the interface
demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
