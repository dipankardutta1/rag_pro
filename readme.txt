pip install virtualenv ## This is may not be required

apt install python3.10-venv # may be required

python3 -m venv .venv # create a virtual env

source .venv/bin/activate # This will activate the virtual env

#install package
pip install langchain langchain-community langchain-openai pinecone pypdf
pip install load_dotenv
pip install -qU langchain-pinecone

pip install sentence-transformers transformers #for huggingfaceembedding
pip install langchain-huggingface

#put installed packages in file for future use
pip freeze > requirements.txt ##

## for installing package in another evv
pip install -r requirements.txt

ull FAISS RAG pipeline using HuggingFace embeddings (free & local) + DeepSeek via OpenRouter.
