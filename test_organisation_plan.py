
from pathlib import Path
from tempfile import TemporaryDirectory

from sentence_transformers import SentenceTransformer
from organizer import (
    create_category_folders,
    generate_organization_plan
)

MODEL_NAME = "intfloat/multilingual-e5-base"

model = SentenceTransformer(MODEL_NAME)

with TemporaryDirectory() as temp:
    test_folder = Path(temp)

    # Create sample files
    samples = [
        ("Python_Notes.txt", "College lecture notes and Python assignments."),
        ("Bank_Bill.txt", "Monthly bank statement and financial expenses."),
        ("Meeting.txt", "Business meeting agenda and client report.")
    ]

    documents = []

    for name, content in samples:
        file_path = test_folder / name
        file_path.write_text(content, encoding="utf-8")

        documents.append({
            "name": name,
            "path": str(file_path),
            "text": content
        })

    # Create category folders
    create_category_folders(test_folder)

    # Generate suggestions without moving files
    plan = generate_organization_plan(
        documents,
        model,
        test_folder
    )

    print("\nORGANIZATION PLAN")
    print("-----------------")

    for item in plan:
        print("File:", item["name"])
        print("Category:", item["category"])
        print("Destination:", item["destination"])
        print("-----------------")

    print("\nFiles have NOT been moved.")
