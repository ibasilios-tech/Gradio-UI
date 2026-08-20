#!/bin/bash

# Quick Start: Gradio AI App with RAG
# Usage: bash run_app.sh

cd /home/isma/Gradio-UI

echo "========================================="
echo "  Gradio AI App with RAG Integration"
echo "========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "my_env" ]; then
    echo "Creating virtual environment..."
    python3 -m venv my_env
fi

# Activate virtual environment
source my_env/bin/activate

echo "Checking dependencies..."
python -m pip install --upgrade pip -q

# Install required packages
echo "Installing/updating required packages..."
python -m pip install \
    gradio \
    transformers \
    sentence-transformers \
    torch \
    langchain \
    langchain-community \
    pypdf \
    -q

echo ""
echo "✅ All dependencies ready!"
echo ""
echo "========================================="
echo "  Starting Gradio Application"
echo "========================================="
echo ""
echo "🌐 Opening: http://127.0.0.1:7860"
echo ""
echo "📚 Available Features:"
echo "  1. 📄 RAG Q&A (PDF Search) - NEW!"
echo "  2. 😊 Sentiment Analysis"
echo "  3. ✍️ Text Generation"
echo "  4. 🔢 Text Embeddings"
echo "  5. 🏷️ Text Classification"
echo "  6. 🧮 Calculator"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Run the application
python gradio_demo.py
