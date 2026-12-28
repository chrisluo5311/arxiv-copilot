import os
from dotenv import load_dotenv
from llama_parse import LlamaParse
from tqdm import tqdm
from .storage import (
    put_text,
    CHUNK_PREFIX,
    UPLOAD_CHUNK_PREFIX,
    store_file,
    UPLOAD_PREFIX,
)

# Load API Key from .env
load_dotenv()
api_key = os.getenv("LLAMAPARSE_API_KEY")

if not api_key:
    raise ValueError("LlamaParse API key not found in .env file!")

# Initialize parser
parser = LlamaParse(api_key=api_key, verbose=True, result_type="markdown")

# use /tmp as temporary space, removed after parsing
TMP_DIR = "/tmp/arxiv-copilot"
os.makedirs(TMP_DIR, exist_ok=True)

def parse_pdf_with_llamaparse(arxiv_id: str, pdf_bytes: bytes | None = None):
    """
    Parse the PDF with LlamaParse
    Args:
        arxiv_id: the arXiv ID of the paper
    Returns:
        None
    """
    # old-style IDs contain a slash (cs/9901001)
    tmp_pdf_path = os.path.join(TMP_DIR, f"{arxiv_id.replace('/', '_')}.pdf")

    # write temporary PDF file
    if pdf_bytes is not None:
        with open(tmp_pdf_path, "wb") as f:
            f.write(pdf_bytes)
    elif not os.path.exists(tmp_pdf_path):
        raise FileNotFoundError("No PDF bytes provided and temp pdf not found.")

    documents = parser.load_data(tmp_pdf_path)
    texts = []
    for doc in tqdm(documents, desc="Parsing PDF"):
        texts.append(doc.text)

    full_text = "\n\n".join(texts)
    storage_key = CHUNK_PREFIX + f"{arxiv_id}.txt"
    put_text(storage_key, full_text)
    print(f"✅ Parsed text saved: {storage_key}")

    # clean up temporary PDF file
    try:
        os.remove(tmp_pdf_path)
    except OSError:
        pass

def parse_file_with_llamaparse(file_name: str, file_bytes: bytes):
    """
    Parse the uploaded file with LlamaParse
    Args:
        file_name: the name of the uploaded file
    Returns:
        None
    """
    tmp_path = os.path.join(TMP_DIR, os.path.basename(file_name))
    with open(tmp_path, "wb") as f:
        f.write(file_bytes)

    # keep the original file
    store_file(tmp_path, UPLOAD_PREFIX + file_name)

    documents = parser.load_data(tmp_path)
    texts = []
    for doc in tqdm(documents, desc="Parsing Uploaded File..."):
        texts.append(doc.text)

    full_text = "\n\n".join(texts)
    storage_key = UPLOAD_CHUNK_PREFIX + f"{file_name}.txt"
    put_text(storage_key, full_text)
    print(f"✅ Uploaded file parsed text saved: {storage_key}")

    try:
        os.remove(tmp_path)
    except OSError:
        pass
