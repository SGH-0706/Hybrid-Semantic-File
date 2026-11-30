
from file_extractor import scan_folder
from database import DocumentDatabase

# Select the folder to scan
folder = input("Enter your test folder path: ").strip().strip('"')

print("\nReading documents...")

documents = scan_folder(folder)

if not documents:
    print("No readable documents found.")
    raise SystemExit

# Create the local database
database = DocumentDatabase()

print("\nSaving documents to SQLite...")

for document in documents:
    database.save_document(document)
    print("Saved:", document["name"])

# Retrieve saved documents
saved_documents = database.get_all_documents()

print("\nDATABASE TEST RESULTS")
print("---------------------")
print("Documents saved:", len(saved_documents))
print("Documents in database:", database.count_documents())

for document in saved_documents:
    print("\nFile:", document["name"])
    print("Path:", document["path"])
    print("Characters:", len(document["text"]))

print("\nDatabase test completed!")
