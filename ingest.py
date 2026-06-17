import requests
import chromadb
import re

from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from chromadb.config import Settings

sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')

persist_dir = './chroma_data'

client = chromadb.PersistentClient(path=persist_dir)

collection = client.get_or_create_collection('cypat_embeddings')

def embed_text(text):
    embeddings = sentence_transformer.encode(text)
    return embeddings

def store_html(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)

    soup = BeautifulSoup(response.text, 'html.parser')
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator='\n', strip=True)
    embeddings = embed_text(text)
    collection.add(
        ids=[url],
        embeddings=embeddings,
        metadatas={"source": url},
        documents=[text]
    )


with open('./sources.txt', 'r') as f:
    sources = f.read().splitlines()

    for source in sources:
        #regex found on stackoverflow, have not tested the validity
        if re.match(r'(https?:\/\/(?:www\.|(?!www))[a-zA-Z0-9][a-zA-Z0-9-]+[a-zA-Z0-9]\.[^\s]{2,}|www\.[a-zA-Z0-9][a-zA-Z0-9-]+[a-zA-Z0-9]\.[^\s]{2,}|https?:\/\/(?:www\.|(?!www))[a-zA-Z0-9]+\.[^\s]{2,}|www\.[a-zA-Z0-9]+\.[^\s]{2,})',
                    source):
            print(f'Processing {source}')
            store_html(source)


# results = collection.query(
#     query_embeddings=embed_text('What is CyberPatriot?'),
#     n_results=2
# )

# for key, value in results.items():
#     print(f'{key}: {value}')