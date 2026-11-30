
import sys
from copy import deepcopy
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QLineEdit,
    QVBoxLayout,
    QHBoxLayout,
    QFileDialog,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QMessageBox,
    QInputDialog,
    QComboBox,
    QScrollArea
)

from PySide6.QtCore import Qt, QThread, Signal, QUrl
from PySide6.QtGui import QDesktopServices

from file_extractor import extract_text, SUPPORTED_EXTENSIONS
from search_engine import HybridSearchEngine
from database import DocumentDatabase
from sentence_transformers import SentenceTransformer
from dynamic_organizer import discover_categories

from organizer import (
    create_category_folders,
    generate_organization_plan,
    organize_approved_files,
    build_plan_from_categories,
    revert_organized_files
)


# ==========================================
# BACKGROUND SEARCH WORKER
# ==========================================

class SearchWorker(QThread):

    status_updated = Signal(str)
    results_ready = Signal(object)
    error_occurred = Signal(str)

    def __init__(self, folder_path, query):
        super().__init__()
        self.folder_path = folder_path
        self.query = query

    def run(self):

        try:
            database = DocumentDatabase()
            documents = []

            folder = Path(self.folder_path)

            new_count = 0
            updated_count = 0
            cached_count = 0
            processed_count = 0
            existing_paths = []

            self.status_updated.emit(
                "Scanning selected folder..."
            )

            # Discover and process files incrementally
            files = (
                path for path in folder.rglob("*")
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_EXTENSIONS
                and not path.name.startswith("~$")
            )

            for index, path in enumerate(files, start=1):

                processed_count = index
                existing_paths.append(str(path.resolve()))

                self.status_updated.emit(
                    f"Checking file {index}: {path.name}"
                )

                try:
                    modified_time = path.stat().st_mtime

                    cached_document = database.get_document(path)

                    # Unchanged file
                    if (
                        cached_document is not None
                        and cached_document["modified_time"] == modified_time
                    ):

                        document = cached_document
                        cached_count += 1

                    else:
                        # New or modified file
                        text = extract_text(path)

                        if not text.strip():
                            continue

                        document = {
                            "name": path.name,
                            "path": str(path.resolve()),
                            "text": text
                        }

                        database.save_document(document)

                        if cached_document is not None:
                            updated_count += 1
                        else:
                            new_count += 1

                    documents.append(document)

                except Exception as file_error:
                    print(
                        f"Could not process {path.name}: {file_error}"
                    )
                    
            deleted_count = database.delete_missing_documents(
                self.folder_path,
                existing_paths
            )

            print("Deleted records:", deleted_count)        
            print("\nINDEXING SUMMARY")
            print("----------------")
            print("Files checked:", processed_count)
            print("New files:", new_count)
            print("Modified files:", updated_count)
            print("Unchanged files:", cached_count)

            if not documents:

                self.results_ready.emit({
                    "documents_found": 0,
                    "results": []
                })

                return

            self.status_updated.emit(
                f"New: {new_count} | "
                f"Updated: {updated_count} | "
                f"Unchanged: {cached_count}"
            )

            # Build hybrid search index
            self.status_updated.emit(
                "Building search index..."
            )

            engine = HybridSearchEngine(
                documents,
                database
            )

            engine.build_index()

            # Search
            self.status_updated.emit(
                "Searching documents..."
            )

            ranked_results = engine.search(
                self.query,
                alpha=0.7,
                top_k=10
            )

            self.results_ready.emit({
                "documents_found": len(documents),
                "results": ranked_results
            })

        except Exception as error:

            self.error_occurred.emit(str(error))


# ==========================================
# MAIN DESKTOP APPLICATION
# ==========================================


class OrganizeWorker(QThread):

    status_updated = Signal(str)
    scan_ready = Signal(object)
    error_occurred = Signal(str)

    def __init__(self, folder_paths):
        super().__init__()
        self.folder_paths = list(folder_paths)

    def run(self):

        try:
            documents = []
            seen_paths = set()

            for folder_index, folder_path in enumerate(
                self.folder_paths,
                start=1
            ):
                folder = Path(folder_path)

                self.status_updated.emit(
                    f"Scanning folder {folder_index} of "
                    f"{len(self.folder_paths)}: {folder.name}"
                )

                for path in folder.rglob("*"):

                    if not path.is_file():
                        continue

                    if (
                        path.suffix.lower() not in SUPPORTED_EXTENSIONS
                        or path.name.startswith("~$")
                    ):
                        continue

                    resolved_path = str(path.resolve())

                    # Avoid duplicate entries if selected folders overlap.
                    if resolved_path in seen_paths:
                        continue

                    seen_paths.add(resolved_path)

                    self.status_updated.emit(
                        f"Checking: {path.name}"
                    )

                    try:
                        text = extract_text(path)

                        if text.strip():
                            documents.append({
                                "name": path.name,
                                "path": resolved_path,
                                "root_folder": str(folder.resolve()),
                                "text": text
                            })

                    except Exception as file_error:
                        print(
                            f"Could not read {path.name}: {file_error}"
                        )

            self.scan_ready.emit(documents)

        except Exception as error:
            self.error_occurred.emit(str(error))


class CategorySuggestionWorker(QThread):

    status_updated = Signal(str)
    categories_ready = Signal(object)
    error_occurred = Signal(str)

    def __init__(self, documents):
        super().__init__()
        self.documents = list(documents)

    def run(self):
        try:
            self.status_updated.emit(
                "Loading multilingual model and analysing document contents..."
            )
            model = SentenceTransformer("intfloat/multilingual-e5-base")
            self.status_updated.emit(
                f"Suggesting categories for {len(self.documents)} documents..."
            )
            categories = discover_categories(self.documents, model)
            self.categories_ready.emit(categories)
        except Exception as error:
            self.error_occurred.emit(str(error))


class HybridSemanticApp(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "Hybrid Semantic File Retrieval System"
        )

        self.setMinimumSize(1050, 700)
        self.organize_worker = None
        self.organize_folder_paths = []
        self.scanned_documents = []
        self.suggested_categories = []
        self.category_worker = None
        self.assignment_undo_history = []
        self.organization_plan = []
        self.organization_move_history = []

        self.folder_path = None
        self.worker = None

        self.setup_ui()
        self.apply_styles()

    # ======================================
    # MAIN INTERFACE
    # ======================================

    def setup_ui(self):

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # SIDEBAR

        sidebar = QWidget()
        sidebar.setFixedWidth(230)

        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(15, 25, 15, 15)

        app_title = QLabel("SmartVault")
        app_title.setObjectName("appTitle")
        app_title.setStyleSheet("""
        color: #405F49;
        font-size: 24px;
        font-weight: bold;
        letter-spacing: 1px;
        padding: 8px 0px 18px 0px;
         """)

        sidebar_layout.addWidget(app_title)

        self.search_page_button = QPushButton("Search Files")
        self.organize_page_button = QPushButton("Organize Files")
        self.settings_page_button = QPushButton("Settings")

        self.search_page_button.clicked.connect(
            lambda: self.pages.setCurrentIndex(0)
        )

        self.organize_page_button.clicked.connect(
            lambda: self.pages.setCurrentIndex(1)
        )

        self.settings_page_button.clicked.connect(
            lambda: self.pages.setCurrentIndex(2)
        )

        sidebar_layout.addWidget(self.search_page_button)
        sidebar_layout.addWidget(self.organize_page_button)
        sidebar_layout.addWidget(self.settings_page_button)

        sidebar_layout.addStretch()

        footer = QLabel("Hybrid Semantic Search")
        footer.setObjectName("footer")

        sidebar_layout.addWidget(footer)

        # PAGES

        self.pages = QStackedWidget()

        self.search_page = self.create_search_page()
        self.organize_page = self.create_organize_page()
        self.settings_page = self.create_settings_page()

        self.pages.addWidget(self.search_page)
        self.pages.addWidget(self.organize_page)
        self.pages.addWidget(self.settings_page)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(self.pages)

    # ======================================
    # SEARCH PAGE
    # ======================================

    def create_search_page(self):

        page = QWidget()
        layout = QVBoxLayout(page)

        layout.setContentsMargins(35, 30, 35, 30)
        layout.setSpacing(15)

        heading = QLabel("Search Your Files")
        heading.setObjectName("pageHeading")

        description = QLabel(
            "Find documents using keywords or natural language."
        )

        self.folder_label = QLabel("No folder selected")
        self.folder_label.setObjectName("folderLabel")

        self.choose_folder_button = QPushButton("Choose Folder")

        self.choose_folder_button.clicked.connect(
            self.choose_folder
        )

        self.query_input = QLineEdit()

        self.query_input.setPlaceholderText(
            "Example: documents about machine learning"
        )

        self.query_input.returnPressed.connect(
            self.search_files
        )

        self.search_button = QPushButton("Search")

        self.search_button.clicked.connect(
            self.search_files
        )

        search_row = QHBoxLayout()
        search_row.addWidget(self.query_input)
        search_row.addWidget(self.search_button)

        self.status_label = QLabel("Ready to search.")
        self.status_label.setObjectName("statusLabel")

        results_heading = QLabel("Search Results")
        results_heading.setObjectName("sectionHeading")

        self.results = QListWidget()
        self.results.setWordWrap(True)

        self.results.itemDoubleClicked.connect(
            self.open_result
        )

        layout.addWidget(heading)
        layout.addWidget(description)
        layout.addSpacing(10)
        layout.addWidget(self.folder_label)
        layout.addWidget(self.choose_folder_button)
        layout.addLayout(search_row)
        layout.addWidget(self.status_label)
        layout.addWidget(results_heading)
        layout.addWidget(self.results)

        return page

    # ======================================
    # CHOOSE FOLDER
    # ======================================

    def choose_folder(self):

        if self.worker is not None and self.worker.isRunning():
            return

        folder = QFileDialog.getExistingDirectory(
            self,
            "Select a Folder to Search"
        )

        if folder:

            self.folder_path = folder

            self.folder_label.setText(
                f"Selected folder: {folder}"
            )

            self.results.clear()

            self.status_label.setText(
                "Folder selected successfully."
            )

    # ======================================
    # START BACKGROUND SEARCH
    # ======================================

    def search_files(self):

        if self.worker is not None and self.worker.isRunning():
            return

        self.results.clear()

        if not self.folder_path:

            self.status_label.setText(
                "Please choose a folder first."
            )

            return

        query = self.query_input.text().strip()

        if not query:

            self.status_label.setText(
                "Please enter a search query."
            )

            return

        self.search_button.setEnabled(False)
        self.choose_folder_button.setEnabled(False)

        self.status_label.setText(
            "Starting background search..."
        )

        self.worker = SearchWorker(
            self.folder_path,
            query
        )

        self.worker.status_updated.connect(
            self.update_status
        )

        self.worker.results_ready.connect(
            self.display_results
        )

        self.worker.error_occurred.connect(
            self.display_error
        )

        self.worker.finished.connect(
            self.search_finished
        )

        self.worker.start()

    # ======================================
    # UPDATE SEARCH STATUS
    # ======================================

    def update_status(self, message):

        self.status_label.setText(message)

    # ======================================
    # DISPLAY SEARCH RESULTS
    # ======================================

    def display_results(self, data):

        self.results.clear()

        documents_found = data["documents_found"]
        ranked_results = data["results"]

        if documents_found == 0:

            self.status_label.setText(
                "Search completed. No readable documents found."
            )

            return

        if not ranked_results:

            self.status_label.setText(
                f"Search completed. Indexed {documents_found} documents, "
                "but no results were returned."
            )

            return

        self.status_label.setText(
            f"Search completed. Found {len(ranked_results)} results "
            f"from {documents_found} documents."
        )

        for rank, result in enumerate(
            ranked_results,
            start=1
        ):

            result_text = (
                f"{rank}. {result['name']}\n"
                f"Hybrid Score: {result['final_score']:.4f}\n"
                f"Semantic Score: {result['semantic_score']:.4f}\n"
                f"Keyword Score: {result['keyword_score']:.4f}\n"
                f"File Path: {result['path']}\n"
                f"Preview: {result['preview'][:200]}\n"
                "Double-click to open this file."
            )

            item = QListWidgetItem(result_text)

            item.setData(
                Qt.ItemDataRole.UserRole,
                result["path"]
            )

            self.results.addItem(item)

    # ======================================
    # DISPLAY ERRORS
    # ======================================

    def display_error(self, message):

        self.results.clear()

        self.results.addItem(
            f"Search failed: {message}"
        )

        self.status_label.setText(
            "Search could not be completed."
        )

    # ======================================
    # SEARCH FINISHED
    # ======================================

    def search_finished(self):

        self.search_button.setEnabled(True)
        self.choose_folder_button.setEnabled(True)

        self.worker = None

    # ======================================
    # OPEN ORIGINAL FILE
    # ======================================

    def open_result(self, item):

        file_path = item.data(
            Qt.ItemDataRole.UserRole
        )

        if not file_path:
            return

        success = QDesktopServices.openUrl(
            QUrl.fromLocalFile(file_path)
        )

        if not success:

            QMessageBox.warning(
                self,
                "Unable to Open File",
                "Windows could not open this document."
            )

    # ======================================
    # ORGANIZE PAGE
    # ======================================

   
    def create_organize_page(self):

        # The outer page stays fixed in the main stacked layout.
        # Its contents scroll vertically instead of being compressed.
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(35, 30, 35, 30)
        layout.setSpacing(10)

        heading = QLabel("Intelligent File Organization")
        heading.setObjectName("pageHeading")

        description = QLabel(
            "Select folders, scan supported documents, and let the system "
            "suggest categories based on document content. You can edit "
            "the suggestions before organizing anything."
        )
        description.setWordWrap(True)

        folders_heading = QLabel("Folders to Scan")
        folders_heading.setObjectName("sectionHeading")
        self.organize_folder_list = QListWidget()
        self.organize_folder_list.setMinimumHeight(85)
        self.organize_folder_list.setMaximumHeight(125)

        folder_buttons = QHBoxLayout()
        self.organize_choose_button = QPushButton("Add Folder")
        self.organize_choose_button.clicked.connect(self.choose_organize_folder)
        self.remove_organize_folder_button = QPushButton("Remove Selected")
        self.remove_organize_folder_button.clicked.connect(
            self.remove_organize_folder
        )
        folder_buttons.addWidget(self.organize_choose_button)
        folder_buttons.addWidget(self.remove_organize_folder_button)

        self.generate_plan_button = QPushButton("Scan Selected Folders")
        self.generate_plan_button.clicked.connect(self.generate_organize_plan)

        self.organize_status_label = QLabel("Add at least one folder to begin.")
        self.organize_status_label.setObjectName("statusLabel")
        self.organize_status_label.setWordWrap(True)

        files_heading = QLabel("Scan Preview — Supported Documents Found")
        files_heading.setObjectName("sectionHeading")
        self.organization_list = QListWidget()
        self.organization_list.setWordWrap(True)
        self.organization_list.setMinimumHeight(150)
        self.organization_list.setMaximumHeight(220)

        categories_heading = QLabel("Automatically Suggested Categories")
        categories_heading.setObjectName("sectionHeading")
        self.suggest_categories_button = QPushButton(
            "Suggest Categories from Document Content"
        )
        self.suggest_categories_button.clicked.connect(
            self.suggest_file_categories
        )
        self.suggest_categories_button.setEnabled(False)

        self.category_list = QListWidget()
        self.category_list.setMinimumHeight(190)
        self.category_list.setMaximumHeight(280)
        self.category_list.itemChanged.connect(self.category_check_changed)
        self.category_list.currentRowChanged.connect(
            self.display_files_for_selected_category
        )
        self.category_list.setToolTip(
            "Tick the categories you want to keep. Select a category to edit it."
        )

        category_buttons = QHBoxLayout()
        self.rename_category_button = QPushButton("Rename Selected")
        self.rename_category_button.clicked.connect(
            self.rename_selected_category
        )
        self.add_category_button = QPushButton("Add Custom Category")
        self.add_category_button.clicked.connect(self.add_custom_category)
        self.delete_category_button = QPushButton("Delete Selected")
        self.delete_category_button.clicked.connect(
            self.delete_selected_category
        )
        category_buttons.addWidget(self.rename_category_button)
        category_buttons.addWidget(self.add_category_button)
        category_buttons.addWidget(self.delete_category_button)

        self.category_help_label = QLabel(
            "Category suggestions will appear here after scanning."
        )
        self.category_help_label.setWordWrap(True)

        assignment_heading = QLabel("Review and Assign Files")
        assignment_heading.setObjectName("sectionHeading")

        self.category_file_list = QListWidget()
        self.category_file_list.setWordWrap(True)
        self.category_file_list.setMinimumHeight(220)
        self.category_file_list.setMaximumHeight(340)
        self.category_file_list.setToolTip(
            "Select a file here to move its suggestion to another category."
        )

        assignment_row = QHBoxLayout()
        self.assignment_category_combo = QComboBox()
        self.assign_file_button = QPushButton("Assign Selected File")
        self.assign_file_button.clicked.connect(self.assign_selected_file)

        self.undo_assignment_button = QPushButton("Undo Last Assignment")
        self.undo_assignment_button.clicked.connect(self.undo_last_assignment)
        self.undo_assignment_button.setEnabled(False)

        assignment_row.addWidget(self.assignment_category_combo)
        assignment_row.addWidget(self.assign_file_button)
        assignment_row.addWidget(self.undo_assignment_button)

        layout.addWidget(heading)
        layout.addWidget(description)
        layout.addWidget(folders_heading)
        layout.addWidget(self.organize_folder_list)
        layout.addLayout(folder_buttons)
        layout.addWidget(self.generate_plan_button)
        layout.addWidget(self.organize_status_label)
        layout.addWidget(files_heading)
        layout.addWidget(self.organization_list)
        layout.addWidget(self.suggest_categories_button)
        layout.addWidget(categories_heading)
        layout.addWidget(self.category_list)
        layout.addLayout(category_buttons)
        layout.addWidget(self.category_help_label)
        layout.addWidget(assignment_heading)
        layout.addWidget(self.category_file_list)
        layout.addLayout(assignment_row)

        movement_heading = QLabel("Physical Organization Preview")
        movement_heading.setObjectName("sectionHeading")
        self.movement_preview_list = QListWidget()
        self.movement_preview_list.setMinimumHeight(150)
        self.movement_preview_list.setWordWrap(True)
        self.prepare_moves_button = QPushButton("Prepare File Movement Preview")
        self.prepare_moves_button.clicked.connect(self.prepare_file_moves)
        self.prepare_moves_button.setEnabled(False)
        self.organize_now_button = QPushButton("Organize Approved Files")
        self.organize_now_button.clicked.connect(self.organize_approved_files)
        self.organize_now_button.setEnabled(False)
        self.revert_moves_button = QPushButton("Revert Last Organization")
        self.revert_moves_button.clicked.connect(self.revert_last_organization)
        self.revert_moves_button.setEnabled(False)
        movement_buttons = QHBoxLayout()
        movement_buttons.addWidget(self.prepare_moves_button)
        movement_buttons.addWidget(self.organize_now_button)
        movement_buttons.addWidget(self.revert_moves_button)
        layout.addWidget(movement_heading)
        layout.addWidget(self.movement_preview_list)
        layout.addLayout(movement_buttons)

        # Keep controls at their intended heights; the user scrolls the page.
        layout.addStretch(1)
        scroll_area.setWidget(content)
        page_layout.addWidget(scroll_area)

        return page

    # ======================================
    # ORGANIZE FOLDER SELECTION AND SCANNING
    # ======================================

    def choose_organize_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "Select a Folder to Scan"
        )

        if not folder:
            return

        folder = str(Path(folder).resolve())

        if folder in self.organize_folder_paths:
            self.organize_status_label.setText(
                "That folder has already been added."
            )
            return

        self.organize_folder_paths.append(folder)
        self.organize_folder_list.addItem(folder)

        self.organization_list.clear()
        self.category_list.clear()
        self.scanned_documents = []
        self.suggested_categories = []
        self.suggest_categories_button.setEnabled(False)
        self.category_help_label.setText(
            "Scan the selected folders before suggesting categories."
        )
        self.organize_status_label.setText(
            f"{len(self.organize_folder_paths)} folder(s) selected. "
            "Add another folder or start the scan."
        )

    def remove_organize_folder(self):

        selected_items = self.organize_folder_list.selectedItems()

        if not selected_items:
            self.organize_status_label.setText(
                "Select a folder in the list to remove it."
            )
            return

        for item in selected_items:
            folder = item.text()

            if folder in self.organize_folder_paths:
                self.organize_folder_paths.remove(folder)

            self.organize_folder_list.takeItem(
                self.organize_folder_list.row(item)
            )

        self.organization_list.clear()
        self.category_list.clear()
        self.scanned_documents = []
        self.suggested_categories = []
        self.suggest_categories_button.setEnabled(False)
        self.category_help_label.setText(
            "Scan the selected folders before suggesting categories."
        )
        self.organize_status_label.setText(
            f"{len(self.organize_folder_paths)} folder(s) selected."
        )

    def generate_organize_plan(self):

        if not self.organize_folder_paths:
            QMessageBox.warning(
                self,
                "Select Folder",
                "Please add at least one folder first."
            )
            return

        if (
            self.organize_worker is not None
            and self.organize_worker.isRunning()
        ):
            return

        self.organization_list.clear()
        self.organize_status_label.setText(
            "Starting scan. Your files will not be moved or changed."
        )

        self.generate_plan_button.setEnabled(False)
        self.organize_choose_button.setEnabled(False)
        self.remove_organize_folder_button.setEnabled(False)

        self.organize_worker = OrganizeWorker(
            self.organize_folder_paths
        )

        self.organize_worker.status_updated.connect(
            self.organize_status_label.setText
        )

        self.organize_worker.scan_ready.connect(
            self.display_scan_preview
        )

        self.organize_worker.error_occurred.connect(
            self.display_organization_error
        )

        self.organize_worker.finished.connect(
            self.organize_finished
        )

        self.organize_worker.start()

    def display_scan_preview(self, documents):

        self.organization_list.clear()
        self.category_list.clear()
        self.category_file_list.clear()
        self.suggested_categories = []
        self.scanned_documents = list(documents)
        self.organization_plan = []
        self.movement_preview_list.clear()
        self.prepare_moves_button.setEnabled(False)
        self.organize_now_button.setEnabled(False)
        self.suggest_categories_button.setEnabled(bool(documents))
        self.category_help_label.setText(
            "Category suggestions will appear here after scanning."
        )

        if not documents:
            self.organize_status_label.setText(
                "Scan complete. No readable PDF, DOCX or TXT documents "
                "were found in the selected folders."
            )
            return

        for document in documents:
            item_text = (
                f"{document['name']}\\n"
                f"{document['path']}"
            )
            list_item = QListWidgetItem(item_text)
            list_item.setData(Qt.ItemDataRole.UserRole, document["path"])
            self.organization_list.addItem(list_item)

        self.organize_status_label.setText(
            f"Scan complete. Found {len(documents)} readable document(s) "
            f"across {len(self.organize_folder_paths)} selected folder(s). "
            "No files were moved, renamed or modified. "
            "You can now generate category suggestions."
        )

    def suggest_file_categories(self):

        if not self.scanned_documents:
            QMessageBox.information(
                self, "No Documents",
                "Scan at least one folder before suggesting categories."
            )
            return

        if self.category_worker is not None and self.category_worker.isRunning():
            return

        self.suggest_categories_button.setEnabled(False)
        self.organize_status_label.setText(
            "Analysing document contents. This may take a little while "
            "for large folders."
        )
        self.category_list.clear()

        self.category_worker = CategorySuggestionWorker(self.scanned_documents)
        self.category_worker.status_updated.connect(self.organize_status_label.setText)
        self.category_worker.categories_ready.connect(self.display_suggested_categories)
        self.category_worker.error_occurred.connect(self.display_organization_error)
        self.category_worker.finished.connect(self.category_suggestion_finished)
        self.category_worker.start()

    def display_suggested_categories(self, categories):

        self.suggested_categories = list(categories)
        self.assignment_undo_history.clear()
        self.undo_assignment_button.setEnabled(False)
        self._refresh_category_list()
        self.prepare_moves_button.setEnabled(bool(self.suggested_categories))

        if not self.suggested_categories:
            self.category_help_label.setText(
                "The system could not form reliable category suggestions "
                "for these documents."
            )
            self.organize_status_label.setText(
                "Category analysis completed, but no categories were suggested."
            )
            return

        self.category_help_label.setText(
            "All suggested categories are selected by default. Untick any "
            "category you do not want to keep. Select a category and use "
            "Rename, Add or Delete to edit suggestions. No files have been moved."
        )
        self.organize_status_label.setText(
            f"Category analysis complete. Suggested {len(self.suggested_categories)} "
            f"categories for {len(self.scanned_documents)} documents. "
            "Nothing has been moved or changed."
        )

    def _refresh_category_list(self):

        self.category_list.blockSignals(True)
        self.category_list.clear()

        for category in self.suggested_categories:
            name = category.get("category_name", "Uncategorized")
            count = len(category.get("files", []))
            status = category.get("status", "Suggested")
            item = QListWidgetItem(
                f"{name}  —  {count} file(s)  [{status}]"
            )
            item.setFlags(
                item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsEnabled
            )
            item.setCheckState(
                Qt.CheckState.Checked
                if category.get("selected", True)
                else Qt.CheckState.Unchecked
            )
            item.setData(Qt.ItemDataRole.UserRole, category)
            self.category_list.addItem(item)

        self.category_list.blockSignals(False)

        self.assignment_category_combo.clear()
        self.assignment_category_combo.addItems([
            category.get("category_name", "Uncategorized")
            for category in self.suggested_categories
        ])

        if self.suggested_categories:
            self.category_list.setCurrentRow(0)
        else:
            self.category_file_list.clear()

    def display_files_for_selected_category(self, row):

        self.category_file_list.clear()

        if row < 0 or row >= len(self.suggested_categories):
            return

        category = self.suggested_categories[row]
        for document in category.get("files", []):
            item = QListWidgetItem(
                f"{document.get('name', 'Unnamed file')}\\n"
                f"{document.get('path', '')}"
            )
            item.setData(Qt.ItemDataRole.UserRole, document)
            self.category_file_list.addItem(item)

    def category_check_changed(self, item):

        category = item.data(Qt.ItemDataRole.UserRole)
        if category is not None:
            category["selected"] = (
                item.checkState() == Qt.CheckState.Checked
            )

    def assign_selected_file(self):

        category_row = self.category_list.currentRow()
        file_item = self.category_file_list.currentItem()
        destination_name = self.assignment_category_combo.currentText()

        if category_row < 0 or file_item is None:
            QMessageBox.information(
                self,
                "Select a File",
                "Select a category, then select a file to reassign."
            )
            return

        if not destination_name:
            QMessageBox.information(
                self,
                "No Destination",
                "Create or select a destination category first."
            )
            return

        source_category = self.suggested_categories[category_row]
        document = file_item.data(Qt.ItemDataRole.UserRole)

        destination_category = next(
            (
                category for category in self.suggested_categories
                if category.get("category_name") == destination_name
            ),
            None
        )

        if destination_category is None:
            QMessageBox.warning(
                self,
                "Category Not Found",
                "The selected destination category no longer exists."
            )
            return

        if destination_category is source_category:
            QMessageBox.information(
                self,
                "Already Assigned",
                "This file is already in that category."
            )
            return

        # Save the current category state so this assignment can be undone.
        self.assignment_undo_history.append(deepcopy(self.suggested_categories))
        self.undo_assignment_button.setEnabled(True)

        source_category["files"] = [
            item for item in source_category.get("files", [])
            if item.get("path") != document.get("path")
        ]

        destination_files = destination_category.setdefault("files", [])
        if not any(
            item.get("path") == document.get("path")
            for item in destination_files
        ):
            destination_files.append(document)

        source_category["file_count"] = len(source_category["files"])
        destination_category["file_count"] = len(destination_files)

        source_category["status"] = (
            "Edited" if source_category.get("status") != "Needs Review"
            else "Needs Review"
        )
        destination_category["status"] = (
            "Edited" if destination_category.get("status") != "Needs Review"
            else "Needs Review"
        )

        self._refresh_category_list()
        self.category_list.setCurrentRow(category_row)

        self.organize_status_label.setText(
            f"Updated suggestion for {document.get('name', 'the selected file')}. "
            "No files have been moved on disk."
        )

    def undo_last_assignment(self):

        if not self.assignment_undo_history:
            self.undo_assignment_button.setEnabled(False)
            return

        self.suggested_categories = self.assignment_undo_history.pop()
        self._refresh_category_list()

        self.undo_assignment_button.setEnabled(
            bool(self.assignment_undo_history)
        )

        self.organize_status_label.setText(
            "The last file assignment has been undone. "
            "The file remains in its original location."
        )

    def prepare_file_moves(self):
        """Build a preview from the user's current category assignments."""

        if not self.suggested_categories:
            QMessageBox.information(
                self, "No Categories", "Generate category suggestions first."
            )
            return

        self.organization_plan = build_plan_from_categories(
            self.suggested_categories
        )
        self.movement_preview_list.clear()

        if not self.organization_plan:
            self.organize_status_label.setText(
                "There are no eligible files to move."
            )
            self.organize_now_button.setEnabled(False)
            return

        for plan_item in self.organization_plan:
            preview = (
                f"{plan_item['name']}  →  {plan_item['category']}\\n"
                f"From: {plan_item['source']}\\n"
                f"To: {plan_item['destination']}"
            )
            item = QListWidgetItem(preview)
            item.setFlags(
                item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, plan_item)
            self.movement_preview_list.addItem(item)

        self.organize_now_button.setEnabled(True)
        self.organize_status_label.setText(
            f"Preview ready: {len(self.organization_plan)} file(s). "
            "Untick any file you do not want to move. Nothing has moved yet."
        )

    def organize_approved_files(self):
        """Move only checked preview items and retain a revert record."""

        approved = []
        for index in range(self.movement_preview_list.count()):
            item = self.movement_preview_list.item(index)
            if item.checkState() == Qt.CheckState.Checked:
                approved.append(item.data(Qt.ItemDataRole.UserRole))

        if not approved:
            QMessageBox.information(
                self, "No Files Selected", "Tick at least one file to organize."
            )
            return

        answer = QMessageBox.question(
            self,
            "Confirm File Organization",
            f"Move {len(approved)} selected file(s) into category folders? "
            "You can use Revert Last Organization to restore successful moves.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        moved_records = organize_approved_files(approved)
        if moved_records:
            self.organization_move_history.append(moved_records)
            self.revert_moves_button.setEnabled(True)

        self.organize_status_label.setText(
            f"Organization complete. Successfully moved {len(moved_records)} "
            "file(s). Files that could not be moved were left in place."
        )
        self.organize_now_button.setEnabled(False)

    def revert_last_organization(self):
        """Restore the most recent batch of moved files to their source paths."""

        if not self.organization_move_history:
            self.revert_moves_button.setEnabled(False)
            return

        answer = QMessageBox.question(
            self,
            "Revert Organization",
            "Move the files from the most recent organization back to their "
            "original locations?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        records = self.organization_move_history[-1]
        restored, skipped = revert_organized_files(records)

        if restored:
            self.organization_move_history.pop()

        self.revert_moves_button.setEnabled(bool(self.organization_move_history))
        self.organize_status_label.setText(
            f"Revert finished. Restored {restored} file(s); "
            f"{skipped} file(s) could not be restored. "
            "A file is never overwritten during revert."
        )

    def rename_selected_category(self):

        row = self.category_list.currentRow()
        if row < 0 or row >= len(self.suggested_categories):
            QMessageBox.information(
                self, "Select a Category", "Please select a category to rename."
            )
            return

        category = self.suggested_categories[row]
        old_name = category.get("category_name", "")
        new_name, accepted = QInputDialog.getText(
            self, "Rename Category", "Enter the new category name:", text=old_name
        )
        if not accepted:
            return

        new_name = new_name.strip()
        if not new_name:
            QMessageBox.warning(self, "Invalid Name", "A category name cannot be empty.")
            return

        if any(
            index != row
            and item.get("category_name", "").casefold() == new_name.casefold()
            for index, item in enumerate(self.suggested_categories)
        ):
            QMessageBox.warning(
                self, "Category Exists", "A category with that name already exists."
            )
            return

        category["category_name"] = new_name
        category["status"] = "Edited"
        self._refresh_category_list()
        self.category_list.setCurrentRow(row)

    def add_custom_category(self):

        name, accepted = QInputDialog.getText(
            self, "Add Custom Category", "Enter a name for the new category:"
        )
        if not accepted:
            return

        name = name.strip()
        if not name:
            return

        if any(
            item.get("category_name", "").casefold() == name.casefold()
            for item in self.suggested_categories
        ):
            QMessageBox.warning(
                self, "Category Exists", "A category with that name already exists."
            )
            return

        self.suggested_categories.append({
            "category_id": f"custom_{len(self.suggested_categories) + 1}",
            "category_name": name,
            "file_count": 0,
            "percentage": 0,
            "files": [],
            "status": "Custom",
            "naming_method": "User-created category",
            "category_similarity": None,
            "silhouette_score": None,
            "selected": True
        })
        self._refresh_category_list()
        self.category_list.setCurrentRow(len(self.suggested_categories) - 1)

    def delete_selected_category(self):

        row = self.category_list.currentRow()
        if row < 0 or row >= len(self.suggested_categories):
            QMessageBox.information(
                self, "Select a Category", "Please select a category to delete."
            )
            return

        category = self.suggested_categories[row]
        if category.get("category_id") == "needs_review":
            QMessageBox.warning(
                self, "Cannot Delete",
                "Needs Review is kept so uncertain files remain visible."
            )
            return

        answer = QMessageBox.question(
            self,
            "Delete Category Suggestion",
            "Remove this category suggestion? Its files will remain in the scan "
            "results and will not be moved or deleted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self.suggested_categories.pop(row)
        self._refresh_category_list()

    def category_suggestion_finished(self):

        self.suggest_categories_button.setEnabled(bool(self.scanned_documents))
        self.category_worker = None

    def display_organization_error(self, message):

        QMessageBox.critical(
            self,
            "Scan Error",
            message
        )
        self.organize_status_label.setText(
            "The folder scan could not be completed."
        )

    def organize_finished(self):

        self.generate_plan_button.setEnabled(True)
        self.organize_choose_button.setEnabled(True)
        self.remove_organize_folder_button.setEnabled(True)
        self.organize_worker = None

    def create_settings_page(self):

        page = QWidget()
        layout = QVBoxLayout(page)

        layout.setContentsMargins(35, 30, 35, 30)

        heading = QLabel("Settings")
        heading.setObjectName("pageHeading")

        description = QLabel(
            "Application information and configuration."
        )

        supported_files = QLabel(
            "Supported formats:\nPDF\nDOCX\nTXT"
        )

        search_method = QLabel(
            "Search method:\n"
            "TF-IDF + Multilingual E5 Embeddings"
        )

        layout.addWidget(heading)
        layout.addWidget(description)
        layout.addWidget(supported_files)
        layout.addWidget(search_method)
        layout.addStretch()

        return page

    # ======================================
    # APPLICATION STYLES
    # ======================================

    def apply_styles(self):

        self.setStyleSheet("""

            QMainWindow {
                background-color: #F5F7FB;
            }

            QWidget {
                color: #202B3C;
                font-family: Arial;
                font-size: 14px;
            }

            QLabel#appTitle {
                color: #FFFFFF;
                font-size: 22px;
                font-weight: bold;
                padding: 10px;
            }

            QLabel#pageHeading {
                color: #172B4D;
                font-size: 27px;
                font-weight: bold;
            }

            QLabel#sectionHeading {
                color: #172B4D;
                font-size: 19px;
                font-weight: bold;
            }

            QLabel#folderLabel {
                color: #52657D;
                padding: 8px;
            }

            QLabel#footer {
                color: #AAB8CC;
                padding: 8px;
            }

            QLabel#statusLabel {
                color: #2563EB;
                padding: 5px;
            }

            QPushButton {
        background-color: #638B70;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 16px;
        font-size: 11pt;
        font-weight: 600;
    }

    QPushButton:hover {
        background-color: #52775E;
    }


            QLineEdit {
                background-color: white;
                color: #202B3C;
                border: 1px solid #D5DCE8;
                border-radius: 7px;
                padding: 12px;
            }

            QListWidget {
                background-color: white;
                color: #202B3C;
                border: 1px solid #D5DCE8;
                border-radius: 8px;
                padding: 10px;
            }

        """)


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    app.setStyleSheet("""
        QWidget {
            background-color: #F3F7F2;
            color: #293A30;
            font-family: "Segoe UI";
            font-size: 10pt;
        }
         QPushButton {
        background-color: #638B70;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 16px;
        font-size: 11pt;
        font-weight: 600;
        }

        QPushButton:hover {
            background-color: #52775E;
        }


        

        QLineEdit, QTextEdit, QPlainTextEdit {
            background-color: #FFFFFF;
            border: 1px solid #D5E1D5;
            border-radius: 7px;
            padding: 8px;
            selection-background-color: #A9C5AD;
        }

        QListWidget {
            background-color: #FFFFFF;
            border: 1px solid #D5E1D5;
            border-radius: 8px;
            padding: 5px;
        }

        QComboBox {
            background-color: #FFFFFF;
            border: 1px solid #D5E1D5;
            border-radius: 7px;
            padding: 7px;
        }

        QScrollBar:vertical {
            background: #E7EEE6;
            width: 9px;
            border-radius: 4px;
        }

        QScrollBar::handle:vertical {
            background: #9BB49E;
            border-radius: 4px;
            min-height: 25px;
        }
    """)

    window = HybridSemanticApp()

    window.show()

    sys.exit(app.exec())
