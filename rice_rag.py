"""Rice disease Q&A with retrieval-augmented generation (RAG).

Put .pdf or .txt files in docs/ and test questions in questions.csv
(columns: question,source  where source is the file that holds the answer).
"""
import csv
from pathlib import Path

import numpy as np
import pdfplumber
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

embedder = SentenceTransformer(EMBED_MODEL)


def read_file(path):
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(path) as pdf:
            return " ".join(page.extract_text() or "" for page in pdf.pages)
    return path.read_text(encoding="utf-8")


def build_index(size=250, overlap=30):
    """Split every document into overlapping word chunks and embed them."""
    chunks = []
    for path in sorted(Path("docs").glob("*")):
        if path.suffix.lower() not in {".pdf", ".txt"}:
            continue
        words = read_file(path).split()
        for start in range(0, len(words), size - overlap):
            chunks.append((path.name, " ".join(words[start:start + size])))
    if not chunks:
        raise SystemExit("No text found. Add .pdf or .txt files to docs/.")
    vectors = embedder.encode([text for _, text in chunks], normalize_embeddings=True)
    return chunks, vectors


def retrieve(question, chunks, vectors, k=3):
    query = embedder.encode([question], normalize_embeddings=True)[0]
    best = np.argsort(vectors @ query)[::-1][:k]
    return [chunks[i] for i in best]


def evaluate(path="questions.csv"):
    """How often is the correct file among the top results?"""
    with open(path, encoding="utf-8-sig") as f:
        tests = list(csv.DictReader(f))
    for size in (80, 150, 250):
        chunks, vectors = build_index(size=size)
        for k in (1, 3):
            hits = sum(
                t["source"] in [name for name, _ in retrieve(t["question"], chunks, vectors, k)]
                for t in tests
            )
            print(f"chunk size {size}, top-{k}: {hits}/{len(tests)} correct")


def chat():
    chunks, vectors = build_index()
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL)
    while True:
        question = input("\nQuestion (or 'exit'): ").strip()
        if question.lower() == "exit":
            break
        found = retrieve(question, chunks, vectors)
        context = "\n\n".join(text for _, text in found)
        messages = [
            {"role": "system", "content": "Answer only from the context. "
             "If the answer is not there, say you do not know."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        output = model.generate(**inputs, max_new_tokens=150, do_sample=False)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        print("\nAnswer:", tokenizer.decode(new_tokens, skip_special_tokens=True))
        print("Sources:", ", ".join(sorted({name for name, _ in found})))


if __name__ == "__main__":
    if Path("questions.csv").exists():
        evaluate()
    chat()
