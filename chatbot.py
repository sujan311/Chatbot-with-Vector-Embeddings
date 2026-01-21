
import os
import time
import uuid
import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

import chromadb
from chromadb.config import Settings

from sentence_transformers import SentenceTransformer


CHAT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"
PERSIST_DIR = "./memory_db"

USER_ID = "user_001"
CONV_ID = "conv_001"

os.makedirs(PERSIST_DIR, exist_ok=True)
print("Persist dir:", PERSIST_DIR)

class SBERTEmbeddings:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        vecs = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )
        return [v.tolist() for v in vecs]


embedder = SBERTEmbeddings()



client = chromadb.PersistentClient(
    path=PERSIST_DIR, settings=Settings(anonymized_telemetry=False)
)

collection = client.get_or_create_collection(
    name="chat_memory",
    metadata={"hnsw:space": "cosine"},
)

print("Collection:", collection.name)


tokenizer = AutoTokenizer.from_pretrained(CHAT_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    CHAT_MODEL,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
)

textgen = pipeline("text-generation", model=model, tokenizer=tokenizer)


def now_ts() -> float:
    return time.time()


def run_chat(
    messages: List[Dict[str, str]],
    max_new_tokens: int = 256,
    temperature: float = 0.2,
) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    out = textgen(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=0.9,
        top_k=50,
    )
    gen = out[0]["generated_text"][len(prompt):]
    return gen.strip()

@dataclass
class MemoryItem:
    id: str
    role: str
    content: str
    user_id: str
    conversation_id: str
    created_at: float


def add_to_memory(items: List[MemoryItem]):
    texts = [i.content for i in items]
    embeddings = embedder.embed_texts(texts)

    collection.add(
        ids=[i.id for i in items],
        documents=texts,
        metadatas=[asdict(i) for i in items],
        embeddings=embeddings,
    )


def retrieve(query: str, top_k: int = 6, where: Optional[Dict] = None):
    q_emb = embedder.embed_texts([query])[0]

    res = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    return list(zip(docs, metas, dists))


SYS_PROMPT = (
    "You are a concise research assistant. "
    "When helpful, cite retrieved notes inline as [memory n]. "
    "If memory seems irrelevant, say so briefly before answering."
)


def build_context(retrieved, char_limit: int = 1600):
    chunks, used = [], 0

    for i, (doc, meta, dist) in enumerate(retrieved, start=1):
        s = (
            f"[memory {i}] role={meta.get('role')} "
            f"dist={dist:.3f} at {int(meta.get('created_at', 0))}\n"
            f"{doc.strip()}\n"
        )
        if used + len(s) > char_limit:
            break
        chunks.append(s)
        used += len(s)

    return "\n".join(chunks) if chunks else "(no highly relevant memory found)"



def answer(user_msg: str, top_k: int = 6) -> str:
    global CONV_ID

    retrieved = retrieve(user_msg, top_k=top_k, where={"user_id": USER_ID})
    context = build_context(retrieved)

    messages = [
        {"role": "system", "content": SYS_PROMPT},
        {
            "role": "user",
            "content": (
                "Use the MEMORY below only if helpful. Then answer the QUESTION.\n\n"
                f"MEMORY:\n{context}\n\n"
                f"QUESTION: {user_msg}"
            ),
        },
    ]

    reply = run_chat(messages)

    add_to_memory(
        [
            MemoryItem(
                str(uuid.uuid4()), "user", user_msg,
                USER_ID, CONV_ID, now_ts()
            ),
            MemoryItem(
                str(uuid.uuid4()), "assistant", reply,
                USER_ID, CONV_ID, now_ts()
            ),
        ]
    )

    return reply


seed_items = [
    MemoryItem(str(uuid.uuid4()), "user", "My name is Geek.",
               USER_ID, CONV_ID, now_ts()),
    MemoryItem(str(uuid.uuid4()), "assistant",
               "Nice to meet you, Geek!",
               USER_ID, CONV_ID, now_ts()),
    MemoryItem(str(uuid.uuid4()), "user",
               "I prefer examples in Python, not JavaScript.",
               USER_ID, CONV_ID, now_ts()),
]

add_to_memory(seed_items)
print("Seeded memory.")

print("\n🤖 Memory Chatbot (type 'exit' to quit)\n")

while True:
    user_msg = input("You: ")
    if user_msg.lower().strip() in ["exit", "quit", "stop"]:
        print("Exiting chat...")
        break

    reply = answer(user_msg)
    print("Assistant:", reply)



last_query = input("\nEnter a query to search in memory: ")

ret = retrieve(last_query, top_k=5, where={"user_id": USER_ID})

if not ret:
    print("No relevant memory found.")
else:
    print(f"\nTop {len(ret)} retrieved memories for query: '{last_query}'\n")
    for i, (doc, meta, dist) in enumerate(ret, start=1):
        ts = time.strftime(
            "%Y-%m-%d %H:%M:%S",
            time.localtime(meta.get("created_at", 0))
        )
        print(f"[{i}] dist={dist:.3f} | role={meta['role']} | at={ts}")
        print(f"    content: {doc}\n")



print("\nTotal items in collection:", collection.count())

ret_filter = collection.query(
    query_texts=["preferences about languages"],
    n_results=3,
    where={"user_id": USER_ID},
    include=["documents", "metadatas"],
)
print("Filtered query docs:", ret_filter.get("documents", [[]])[0])

peek = collection.peek(5)
print("\nPeek IDs:", peek.get("ids"))
print("Peek metadatas (first 2):", json.dumps(
    peek.get("metadatas")[:2], indent=2
))

print("\nPersisted files:")
for root, dirs, files in os.walk(PERSIST_DIR):
    for f in files:
        print(os.path.join(root, f))


client2 = chromadb.PersistentClient(
    path=PERSIST_DIR, settings=Settings(anonymized_telemetry=False)
)
col2 = client2.get_or_create_collection(name="chat_memory")

print("\nReopened count:", col2.count())
print(col2.query(query_texts=["What is my name?"], n_results=3))
