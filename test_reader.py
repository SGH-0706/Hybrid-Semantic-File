
from pathlib import Path
from file_extractor import scan_folder

folder = input("Enter a folder path to test: ").strip().strip('"')

if not Path(folder).is_dir():
    print("Folder not found. Check the path.")
else:
    documents = scan_folder(folder)

    print(f"\nDocuments successfully read: {len(documents)}")

    for document in documents:
        print(f"\nFile: {document['name']}")
        print(f"Characters extracted: {len(document['text'])}")
        print(f"Path: {document['path']}")
