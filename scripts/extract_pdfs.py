from pathlib import Path
from pypdf import PdfReader

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Source and destination directories
SOURCE_DIR = BASE_DIR / "01_Domain_Documents"
OUTPUT_DIR = BASE_DIR / "02_Preprocessed_Data" / "extracted_text"

def extract_pdfs():

    total_pages = 0
    total_chars = 0

    for category_dir in sorted(SOURCE_DIR.iterdir()):

        if not category_dir.is_dir():
            continue

        pdf_files = sorted(category_dir.glob("*.pdf"))

        if not pdf_files:
            continue

        category_output = OUTPUT_DIR / category_dir.name
        category_output.mkdir(parents=True, exist_ok=True)

        for pdf_path in pdf_files:

            print(f"\nProcessing: {pdf_path.name}")

            reader = PdfReader(str(pdf_path))

            output_path = (
                category_output / f"{pdf_path.stem}.txt"
            )

            page_count = len(reader.pages)
            extracted_chars = 0
            nonempty_pages = 0

            with output_path.open("w", encoding="utf-8") as output:

                for page_number, page in enumerate(
                    reader.pages, start=1
                ):

                    try:
                        text = page.extract_text() or ""
                    except Exception as error:
                        print(
                            f"Page {page_number} error: {error}"
                        )
                        text = ""

                    if text.strip():
                        nonempty_pages += 1
                        extracted_chars += len(text)

                    output.write(
                        f"\n\n===== PAGE {page_number} =====\n\n"
                    )
                    output.write(text)

                    if page_number % 500 == 0:
                        print(
                            f"Processed {page_number}/{page_count}"
                        )

            total_pages += page_count
            total_chars += extracted_chars

            print(f"Completed: {pdf_path.name}")
            print(f"Pages: {page_count}")
            print(f"Non-empty pages: {nonempty_pages}")
            print(f"Characters: {extracted_chars}")
            print(f"Saved: {output_path}")

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Total pages processed: {total_pages}")
    print(f"Total extracted characters: {total_chars}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    extract_pdfs()
