#!/bin/bash

# Quick Start: Gradio AI App with RAG
# Usage: bash run_app.sh

cd "$(dirname "$0")"

echo "========================================="
echo "  Gradio AI App with RAG Integration"
echo "========================================="
echo ""

VENV_DIR=".venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
    VENV_DIR="my_env"
fi

# Check if the fallback virtual environment exists
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# Activate virtual environment
source "$VENV_DIR/bin/activate"

echo "Checking dependencies..."
python -m pip install --upgrade pip -q

# Install the versions required by the application
echo "Installing/updating required packages..."
python -m pip install -r requirements.txt -q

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
