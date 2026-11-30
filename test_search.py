
import time

from file_extractor import scan_folder
from search_engine import HybridSearchEngine

folder = input("Enter your test folder path: ").strip().strip('"')

print("\nReading documents...")

start = time.perf_counter()
documents = scan_folder(folder)
scan_time = time.perf_counter() - start

if not documents:
    print("No readable documents found.")
    raise SystemExit

print(f"Found {len(documents)} documents.")
print(f"Document scanning time: {scan_time:.2f} seconds")

print("\nLoading the hybrid search engine...")
print("The first run may take time to download the multilingual model.")

engine = HybridSearchEngine(documents)

start = time.perf_counter()
engine.build_index()
index_time = time.perf_counter() - start

print(f"\nIndex building time: {index_time:.2f} seconds")
print("Search engine ready!")

while True:
    query = input("\nEnter a search query (or type exit): ").strip()

    if query.lower() == "exit":
        break

    start = time.perf_counter()
    results = engine.search(query, alpha=0.7, top_k=5)
    search_time = time.perf_counter() - start

    print(f"\nSearch time: {search_time:.4f} seconds")

    if not results:
        print("No results.")
        continue

    for rank, result in enumerate(results, start=1):
        print(f"\n{rank}. {result['name']}")
        print(f"Hybrid score: {result['final_score']:.4f}")
        print(f"Semantic score: {result['semantic_score']:.4f}")
        print(f"Keyword score: {result['keyword_score']:.4f}")
        print(f"Path: {result['path']}")
        print(f"Preview: {result['preview'][:200]}")
