import time
from ingest import ingest_pdf
from index import VectorStore
from llm import stream_answer

# --- Settings: edit these values without touching the rest of the script ---
PDF_PATH = "sample_docs/Cloud_Computing_Unit_III_IV_2_Hour_Crash_Guide.pdf"
ON_TOPIC = ["What is SaaS?", "What is NIST Cloud Architecture?", "What is cloud bursting?"]
OFF_TOPIC = ["Who won the 2018 World Cup?", "hi", "What is the capital of France?"]
K = 4
CALL_LLM = True
MODEL_PROVIDER = "groq"
MODEL_NAME = "openai/gpt-oss-20b"


# Search one group of questions so we can compare on-topic vs off-topic scores cleanly.
def search_group(store, questions, label):
    top_scores = []
    first_hits = []
    for index_q, q in enumerate(questions):
        print(f"\n=== Question ({label}): {q} ===")
        t0 = time.perf_counter()
        hits = store.search_store(q, top_k=K)
        print(f"search time: {time.perf_counter() - t0:.2f}s")
        if index_q == 0:
            first_hits = hits
        top_scores.append(hits[0]["score"] if hits else 0.0)
        for i, hit in enumerate(hits, 1):
            snippet = hit["chunk"]["text"][:80].replace("\n", " ")
            print(f"  {i}. score {hit['score']:.2f} | page {hit['chunk']['page']} | {snippet}")
    return top_scores, first_hits


def main():
    # Step 1: Load and split the PDF into chunks to verify extraction works.
    print("=== STEP 1: Load PDF ===")
    file_name = PDF_PATH.split("/")[-1]
    with open(PDF_PATH, "rb") as f:
        chunks = ingest_pdf(f, file_name=file_name)
    print(f"Chunks created: {len(chunks)}")
    print(f"First 200 chars: {chunks[0]['text'][:200]}")

    # Step 2: Build the FAISS index with min_similarity=0.0 so no hits get hidden.
    print("\n=== STEP 2: Build index ===")
    t0 = time.perf_counter()
    store = VectorStore(chunks=chunks, min_similarity=0.0)
    print(f"Index built in {time.perf_counter() - t0:.2f}s")

    # Step 3: Search all on-topic and off-topic questions and print their top K hits.
    print("\n=== STEP 3: Search questions ===")
    on_scores, first_on_hits = search_group(store, ON_TOPIC, "on-topic")
    off_scores, _ = search_group(store, OFF_TOPIC, "off-topic")

    # Step 4: Compare the lowest on-topic score and highest off-topic score to suggest a cutoff.
    print("\n=== SUMMARY ===")
    lowest_on = min(on_scores)
    highest_off = max(off_scores)
    suggested = (lowest_on + highest_off) / 2
    print(f"Lowest on-topic top score:   {lowest_on:.2f}")
    print(f"Highest off-topic top score: {highest_off:.2f}")
    print(f"Suggested MIN_SCORE: {suggested:.2f}")
    if lowest_on <= highest_off:
        print("Warning: the cutoff cannot separate them, check chunking")

    # Step 5: Stream one real LLM answer to verify API keys and measure response speed.
    if CALL_LLM:
        print("\n=== STEP 4: Stream LLM answer ===")
        try:
            t0 = time.perf_counter()
            first_time = None
            parts = []
            for piece in stream_answer(ON_TOPIC[0], first_on_hits, MODEL_PROVIDER, MODEL_NAME):
                if first_time is None:
                    first_time = time.perf_counter() - t0
                parts.append(piece)
            total_time = time.perf_counter() - t0
            if first_time is None:
                first_time = total_time
            print("".join(parts))
            print(f"First token: {first_time:.2f}s | Total: {total_time:.2f}s")
        except Exception as err:
            print(f"LLM error: {type(err).__name__}: {err}")


if __name__ == "__main__":
    main()
