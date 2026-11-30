
from pathlib import Path

from file_extractor import scan_folder
from search_engine import HybridSearchEngine


# ---------------------------------
# 1. LOAD EVALUATION DOCUMENTS
# ---------------------------------

TEST_FOLDER = Path(__file__).parent / "evaluation_documents"

documents = scan_folder(TEST_FOLDER)

print("Total documents loaded:", len(documents))

if len(documents) != 25:
    print("WARNING: Expected 25 documents. Check the evaluation folder.")

if not documents:
    raise RuntimeError("No documents found in the evaluation folder.")


# ---------------------------------
# 2. BUILD SEARCH INDEX
# ---------------------------------

engine = HybridSearchEngine(documents)

print("\nBuilding search index...")
engine.build_index()


# ---------------------------------
# 3. EVALUATION QUERIES
# ---------------------------------

evaluation_queries = [

    # Original five queries

    {
        "query": "Python programming assignments",
        "relevant_files": ["Python_Notes.txt"]
    },
    {
        "query": "bank transactions and expenses",
        "relevant_files": ["Bank_Statement.txt"]
    },
    {
        "query": "meeting discussions and work reports",
        "relevant_files": ["Meeting_Report.txt"]
    },
    {
        "query": "travel plans and holiday details",
        "relevant_files": ["Travel_Plan.txt"]
    },
    {
        "query": "software development documentation",
        "relevant_files": ["Project_Documentation.txt"]
    },

    # Education queries

    {
        "query": "semester revision and previous question papers",
        "relevant_files": ["Exam_Preparation.txt"]
    },
    {
        "query": "writing Python code and debugging programming errors",
        "relevant_files": ["Programming_Assignment.txt"]
    },
    {
        "query": "professor lectures and classroom explanations",
        "relevant_files": ["Class_Notes.txt"]
    },
    {
        "query": "video lessons and online certification learning",
        "relevant_files": ["Online_Course.txt"]
    },

    # Finance queries

    {
        "query": "monthly income and household spending plan",
        "relevant_files": ["Monthly_Budget.txt"]
    },
    {
        "query": "income tax returns and deductions",
        "relevant_files": ["Tax_Records.txt"]
    },
    {
        "query": "proof of purchases and shopping payments",
        "relevant_files": ["Shopping_Receipts.txt"]
    },
    {
        "query": "loan repayment and interest rates",
        "relevant_files": ["Loan_Details.txt"]
    },

    # Work queries

    {
        "query": "project milestones and submission dates",
        "relevant_files": ["Project_Deadline.txt"]
    },
    {
        "query": "team responsibilities and pending tasks",
        "relevant_files": ["Team_Meeting.txt"]
    },
    {
        "query": "business services and estimated project costs",
        "relevant_files": ["Client_Proposal.txt"]
    },
    {
        "query": "workplace workshops and employee skill development",
        "relevant_files": ["Employee_Training.txt"]
    },

    # Personal queries

    {
        "query": "sightseeing and hotel arrangements for vacation",
        "relevant_files": ["Holiday_Itinerary.txt"]
    },
    {
        "query": "daily habits and career ambitions",
        "relevant_files": ["Personal_Goals.txt"]
    },
    {
        "query": "cooking ingredients and baking instructions",
        "relevant_files": ["Recipe_Collection.txt"]
    },
    {
        "query": "medical appointments and fitness information",
        "relevant_files": ["Health_Records.txt"]
    },

    # Projects queries

    {
        "query": "application architecture and database structure",
        "relevant_files": ["Software_Design.txt"]
    },
    {
        "query": "software defects and debugging errors",
        "relevant_files": ["Bug_Tracking.txt"]
    },
    {
        "query": "SQL tables and relationships between stored records",
        "relevant_files": ["Database_Management.txt"]
    },
    {
        "query": "frontend backend and website programming",
        "relevant_files": ["Web_Development.txt"]
    },
        # Additional paraphrased queries

    {
        "query": "How to prepare for upcoming college exams",
        "relevant_files": ["Exam_Preparation.txt"]
    },
    {
        "query": "Planning monthly savings, rent, groceries and household expenses",
        "relevant_files": ["Monthly_Budget.txt"]
    },
    {
        "query": "What was discussed during the last team gathering?",
        "relevant_files": ["Team_Meeting.txt"]
    },
    {
        "query": "Places to visit and activities planned during my trip",
        "relevant_files": ["Holiday_Itinerary.txt"]
    },
    {
        "query": "Instructions for preparing homemade food and desserts",
        "relevant_files": ["Recipe_Collection.txt"]
    },
    {
        "query": "Finding and recording problems in a software application",
        "relevant_files": ["Bug_Tracking.txt"]
    },
    {
        "query": "Learning materials from an internet-based course",
        "relevant_files": ["Online_Course.txt"]
    },
    {
        "query": "Details about borrowed money and how to pay it back",
        "relevant_files": ["Loan_Details.txt"]
    },
    {
        "query": "Designing the architecture, database structure and user interfaces of a software system",
        "relevant_files": ["Software_Design.txt"]
    },
    {
        "query": "Information about doctor visits and personal wellbeing",
        "relevant_files": ["Health_Records.txt"]
    }
]


# ---------------------------------
# 4. SEARCH METHODS
# ---------------------------------

methods = {
    "Keyword-only": 0.0,
    "Semantic-only": 1.0,
    "Hybrid (30:70)": 0.3,
    "Hybrid (50:50)": 0.5,
    "Hybrid (70:30)": 0.7,
    "Hybrid (90:10)": 0.9
}


# ---------------------------------
# 5. RUN EVALUATION
# ---------------------------------

for method, alpha in methods.items():

    correct = 0

    print("\n================================")
    print(method)
    print("================================")

    for item in evaluation_queries:

        results = engine.search(
            item["query"],
            alpha=alpha,
            top_k=1
        )

        expected = {
            name.casefold()
            for name in item["relevant_files"]
        }

        actual = (
            results[0]["name"].casefold()
            if results else ""
        )

        is_correct = actual in expected

        if is_correct:
            correct += 1

        print("\nQuery:", item["query"])
        print("Expected:", item["relevant_files"][0])
        print("Retrieved:", actual)
        print("Correct:", is_correct)

    accuracy = (
        correct / len(evaluation_queries)
    ) * 100

    print("\nCorrect results:", correct, "/", len(evaluation_queries))
    print(f"Accuracy: {accuracy:.2f}%")


# ---------------------------------
# 6. EVALUATION COMPLETE
# ---------------------------------

print("\n================================")
print("EVALUATION COMPLETED")
print("Total documents:", len(documents))
print("Total queries:", len(evaluation_queries))
print("Search methods tested:", len(methods))
print("================================")
