from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from dotenv import load_dotenv
from langchain.schema import HumanMessage
import os
import httpx
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings


client= httpx.Client(verify=False)

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")
pinecone_env = os.getenv("PINECONE_ENVIRONMENT")



pc = Pinecone(api_key=pinecone_api_key)

index_name = "langchain-test-index"  # change if desired

existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]

if index_name not in existing_indexes:
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pc.describe_index(index_name).status["ready"]:
        time.sleep(1)

index = pc.Index(index_name)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = PineconeVectorStore(index=index, embedding=embeddings)


loader = PyPDFLoader("example.pdf")
documents = loader.load()

# 2. Split text
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = splitter.split_documents(documents)

vector_store.add_documents(documents=documents)

#results = vector_store.similarity_search(query="Technical",k=3)
#for doc in results:
#    print(f"* {doc.page_content} [{doc.metadata}]")




# 5. Retriever + LLM
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
llm = ChatOpenAI(
	base_url="https://openrouter.ai/api/v1",
	model="deepseek/deepseek-r1:free",
	#api_key="sk_sGq5BC4WVazYai_HRmSAiA",
	api_key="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",
	http_client=client
      )

qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, chain_type="stuff")

# 6. Query
query = "Write test cases for each functionality"
result = qa_chain.run(query)

print("\n🔎 Answer:")
print(result)
"""
llm=ChatOpenAI(
  base_url="https://openrouter.ai/api/v1",
  model="deepseek/deepseek-r1:free",
  #api_key="sk_sGq5BC4WVazYai_HRmSAiA",
  api_key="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",
  http_client=client
)
message = HumanMessage(content="What is moon")
val=llm.invoke([message])
"""
