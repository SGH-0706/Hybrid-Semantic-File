
from file_extractor import scan_folder

from dynamic_organizer import (
    discover_categories,
    evaluate_cluster_similarity,
    compare_cluster_counts
)
from pathlib import Path
from sentence_transformers import SentenceTransformer

TEST_FOLDER = Path(__file__).parent / "evaluation_documents"

print("Scanning documents...")

documents = scan_folder(TEST_FOLDER)

print("Documents found:", len(documents))
print("\nDiscovering categories...")

categories = discover_categories(documents)

print("\nDISCOVERED GROUPS")

for category in categories:
    print("\n", category["category_name"])
    print("Files:", category["file_count"])
    print("Percentage:", category["percentage"], "%")

    for document in category["files"]:
        print(" -", document["name"])

print("\nCLUSTER QUALITY ANALYSIS")

model = SentenceTransformer("intfloat/multilingual-e5-base")

evaluate_cluster_similarity(categories, model)
print("\nCOMPARING CLUSTER COUNTS")

compare_cluster_counts(documents, model)
print("\nDETAILED CATEGORY CONTENTS")

for category in categories:
    print(f"\n{category['category_name']}")

    for document in category["files"]:
        print(" -", document["name"])