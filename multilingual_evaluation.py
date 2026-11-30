
from pathlib import Path
from file_extractor import scan_folder
from search_engine import HybridSearchEngine

# Use the same test documents as the English evaluation
TEST_FOLDER = Path(__file__).parent / "evaluation_documents"

# Multilingual test queries
evaluation_queries = [
    # English
    {
        "query": "monthly household income and expenses",
        "expected": "Monthly_Budget.txt"
    },
    {
        "query": "software architecture and database design",
        "expected": "Software_Design.txt"
    },

    # Tamil
    {
        "query": "மாதாந்திர வருமானம் மற்றும் குடும்ப செலவுகள்",
        "expected": "Monthly_Budget.txt"
    },
    {
        "query": "மென்பொருள் வடிவமைப்பு மற்றும் தரவுத்தள அமைப்பு",
        "expected": "Software_Design.txt"
    },
    {
        "query": "சமையல் செய்முறைகள் மற்றும் உணவு தயாரித்தல்",
        "expected": "Recipe_Collection.txt"
    },

    # Hindi
    {
        "query": "मासिक आय और घरेलू खर्च",
        "expected": "Monthly_Budget.txt"
    },
    {
        "query": "सॉफ्टवेयर डिजाइन और डेटाबेस संरचना",
        "expected": "Software_Design.txt"
    },
    {
        "query": "खाना बनाने की विधियां और सामग्री",
        "expected": "Recipe_Collection.txt"
    }
]


def main():
    print("Scanning evaluation documents...")

    documents = scan_folder(TEST_FOLDER)

    if not documents:
        print("No documents found!")
        return

    print("Total documents:", len(documents))

    engine = HybridSearchEngine(documents)
    engine.build_index()

    correct = 0
    total = len(evaluation_queries)

    print("\nMULTILINGUAL SEARCH EVALUATION")
    print("=" * 45)

    for item in evaluation_queries:
        query = item["query"]
        expected = item["expected"]

        results = engine.search(query, alpha=0.5, top_k=3)

        retrieved = [
            result["name"] for result in results
        ]

        found = any(
            name.lower() == expected.lower()
            for name in retrieved
        )

        if found:
            correct += 1

        print("\nQuery:", query)
        print("Expected:", expected)
        print("Top 3 retrieved:", retrieved)
        print("Correct:", found)

    accuracy = (correct / total) * 100

    print("\n" + "=" * 45)
    print("MULTILINGUAL EVALUATION RESULTS")
    print("Correct:", correct, "/", total)
    print(f"Top-3 Accuracy: {accuracy:.2f}%")
    print("=" * 45)


if __name__ == "__main__":
    main()
