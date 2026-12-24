# Rice Disease RAG

Question answering over three Wikipedia articles (rice blast, bacterial blight,
brown spot) using all-MiniLM-L6-v2 for retrieval and Qwen2.5-0.5B-Instruct for answers.

## Data
- https://en.wikipedia.org/wiki/Magnaporthe_grisea
- https://en.wikipedia.org/wiki/Xanthomonas_oryzae
- https://en.wikipedia.org/wiki/Cochliobolus_miyabeanus

## Run
Save the articles as PDFs in `docs/`, then:

    pip install sentence-transformers transformers pdfplumber
    python rice_rag.py

## Retrieval evaluation
9 hand-written questions. A hit means the correct source file was retrieved.

| Chunk size (words) | Top-1 | Top-3 |
|---|---|---|
| 80 | 6/9 | 7/9 |
| 150 | 5/9 | 7/9 |
| 250 | 6/9 | 9/9 |

## Limitations
The test set is very small, the chunk size was chosen on the same questions,
and answer correctness was not measured. The small model can give weak answers.
