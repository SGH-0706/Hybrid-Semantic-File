
from sentence_transformers import SentenceTransformer
from organizer import suggest_category

MODEL_NAME = "intfloat/multilingual-e5-base"

model = SentenceTransformer(MODEL_NAME)

test_documents = [
    "These are my Python programming assignments and lecture notes.",
    "Monthly bank statement, expenses, tax payments and savings.",
    "Meeting agenda, client report and business presentation.",
    "My personal travel plans and holiday photographs.",
    "Software project documentation and technical specifications."
]

for text in test_documents:
    category, similarity = suggest_category(text, model)

    print("Document:", text)
    print("Suggested category:", category)
    print("Similarity score:", round(similarity, 3))
    print("-----------------------------")
