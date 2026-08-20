pip install virtualenv
virtualenv my_env # create a virtual environment named my_env
source my_env/bin/activate # activate my_env

# installing necessary packages in my_env (open-source alternatives)
python3 -m pip install \
gradio==4.44.0 \
jinja2==3.1.4 \
pydantic==2.10.6 \
huggingface_hub==0.23.0 \
fastapi==0.112.2 \
starlette==0.37.2 \
uvicorn==0.30.6 \
transformers>=4.30.0 \
sentence-transformers>=2.2.0 \
ollama>=0.0.9 \
langchain==0.2.11 \
langchain-community==0.2.10 \
pypdf \
chromadb
