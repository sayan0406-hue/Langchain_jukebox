from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os

# Set User-Agent so Flipkart allows the request
#os.environ["USER_AGENT"] = (
#    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
#    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36"
#)

load_dotenv()

model = ChatOpenAI()
parser = StrOutputParser()

prompt = PromptTemplate(
    template="Answer the following question:\n{question}\n\nBased on the following text:\n{text}",
    input_variables=["question", "text"],
)

url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
loader = WebBaseLoader(url)
docs = loader.load()

# Split into smaller chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

chain = prompt | model | parser

# Loop through chunks and ask the question
for i, chunk in enumerate(chunks):  
    result = chain.invoke({
        "question": "What is Artificial Intelligence?",
        "text": chunk.page_content
    })
    print(f"Chunk {i} answer:", result)
