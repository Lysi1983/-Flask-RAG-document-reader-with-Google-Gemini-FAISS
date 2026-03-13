"""
RAG с LangChain, Google embeddings и FAISS.
Отделен индекс за всеки документ; манифест за списък и изтриване.
"""
import json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import Docx2txtLoader, DirectoryLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document

load_dotenv()

# Конфигурация
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DOCS_DIR = Path(__file__).parent / "docs"
FAISS_INDEX_DIR = Path(__file__).parent / "faiss_index"
MANIFEST_FILE = FAISS_INDEX_DIR / "manifest.json"
# За само текст: "gemini-embedding-001"
EMBEDDING_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"


def _read_manifest():
    if not MANIFEST_FILE.exists():
        return []
    with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_manifest(entries: list):
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


def list_indexes():
    """Връща списък от {id, filename} за всички индекси."""
    return _read_manifest()


def _slug(s: str) -> str:
    s = re.sub(r"[^\w\-.]", "_", s)
    return (s[:80] + "..") if len(s) > 80 else s


def create_index_for_document(file_path: Path) -> tuple:
    """
    Създава отделен FAISS индекс за един документ.
    Връща (index_id, брой chunks). Записва в faiss_index/<id>/ и обновява манифеста.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    chunks = load_single_document(path)
    if not chunks:
        raise ValueError("Документът е празен или не може да се прочете.")
    index_id = _slug(path.stem) + "_" + uuid.uuid4().hex[:8]
    index_dir = FAISS_INDEX_DIR / index_id
    index_dir.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(index_dir))
    manifest = _read_manifest()
    manifest.append({"id": index_id, "filename": path.name})
    _write_manifest(manifest)
    return index_id, len(chunks)


def _safe_index_id(index_id: str) -> bool:
    """Валидира index_id — само букви, цифри, тире, точка и долна черта."""
    return bool(re.fullmatch(r"[\w\-\.]{1,120}", index_id))


def delete_index(index_id: str) -> bool:
    """Изтрива индекс по id."""
    import shutil
    if not _safe_index_id(index_id):
        return False
    manifest = _read_manifest()
    entry = next((e for e in manifest if e["id"] == index_id), None)
    if not entry:
        return False
    index_dir = FAISS_INDEX_DIR / index_id
    if index_dir.exists():
        shutil.rmtree(index_dir)
    manifest = [e for e in manifest if e["id"] != index_id]
    _write_manifest(manifest)
    return True


def load_and_split_documents():
    """Зарежда PDF, .txt и .docx от docs/ и ги разделя на chunks (за CLI)."""
    if not DOCS_DIR.exists():
        return []
    docs = []
    pdf_loader = DirectoryLoader(
        str(DOCS_DIR), glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True
    )
    txt_loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True,
    )
    docx_loader = DirectoryLoader(
        str(DOCS_DIR), glob="**/*.docx", loader_cls=Docx2txtLoader, show_progress=True
    )
    docs.extend(pdf_loader.load())
    docs.extend(txt_loader.load())
    docs.extend(docx_loader.load())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return splitter.split_documents(docs)


log = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 50
EMBED_RETRY_WAIT = 5
EMBED_MAX_RETRIES = 6


class _RateLimitedEmbeddings(GoogleGenerativeAIEmbeddings):
    """Wrapper с retry при rate limit (429) и малки batch-ове."""

    def embed_documents(self, texts: list[str], **kwargs):
        all_embeddings = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            for attempt in range(1, EMBED_MAX_RETRIES + 1):
                try:
                    result = super().embed_documents(batch, **kwargs)
                    all_embeddings.extend(result)
                    break
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        wait = EMBED_RETRY_WAIT * attempt
                        log.warning("Rate limit, изчакване %ds (batch %d/%d, опит %d)...",
                                    wait, i // EMBED_BATCH_SIZE + 1,
                                    (len(texts) - 1) // EMBED_BATCH_SIZE + 1, attempt)
                        time.sleep(wait)
                    else:
                        raise
            else:
                raise RuntimeError(f"Превишен rate limit след {EMBED_MAX_RETRIES} опита.")
            if i + EMBED_BATCH_SIZE < len(texts):
                time.sleep(1)
        return all_embeddings


def get_embeddings():
    """Връща инстанция на Google embeddings с rate-limit retry."""
    return _RateLimitedEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


def get_or_build_faiss_index(force_rebuild: bool = False):
    """За CLI: един общ индекс от всички документи в docs/."""
    embeddings = get_embeddings()
    legacy_index = FAISS_INDEX_DIR / "index.faiss"
    if not force_rebuild and legacy_index.exists():
        return FAISS.load_local(
            str(FAISS_INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    chunks = load_and_split_documents()
    if not chunks:
        raise FileNotFoundError(
            f"Няма документи в {DOCS_DIR}. Добавете PDF, .txt или .docx в docs/."
        )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(FAISS_INDEX_DIR))
    return vectorstore


def load_single_document(file_path: Path):
    """Зарежда един файл (PDF, .txt или .docx) и го разделя на chunks."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    suf = path.suffix.lower()
    if suf == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suf == ".txt":
        loader = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
    elif suf in (".docx", ".doc"):
        loader = Docx2txtLoader(str(path))
    else:
        raise ValueError("Поддържат се само .pdf, .txt и .docx файлове.")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return splitter.split_documents(docs)


def get_llm():
    """Връща LLM за чат (без RAG)."""
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0,
    )


class _MergedRetriever(BaseRetriever):
    """Обединява няколко retriever-а: пита всички и слепва документите (до общо k)."""
    retrievers: list
    k_per: int = 4

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None):
        seen = set()
        out = []
        for retriever in self.retrievers:
            docs = retriever.invoke(query)
            for d in docs[: self.k_per]:
                key = (d.page_content[:200], d.metadata.get("source"))
                if key not in seen:
                    seen.add(key)
                    out.append(d)
        return out

    @property
    def _llm_type(self) -> str:
        return "merged"


def get_rag_chain_for_indexes(index_ids: list):
    """
    Зарежда избраните индекси, обединява търсенето и връща RAG верига.
    index_ids: списък от id от манифеста.
    """
    if not index_ids:
        raise ValueError("Изберете поне един индекс.")
    embeddings = get_embeddings()
    retrievers = []
    for iid in index_ids:
        if not _safe_index_id(iid):
            continue
        index_dir = FAISS_INDEX_DIR / iid
        if not index_dir.exists():
            continue
        vs = FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        retrievers.append(vs.as_retriever(search_kwargs={"k": 4}))
    if not retrievers:
        raise ValueError("Няма валидни индекси.")
    merged = _MergedRetriever(retrievers=retrievers, k_per=4)
    return build_rag_chain_with_retriever(merged)


def build_rag_chain_with_retriever(retriever):
    """Създава RAG верига с даден retriever."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Отговаряй само въз основа на следния контекст от документи. Ако отговорът не е в контекста, кажи че не знаеш.\n\nКонтекст:\n{context}"),
        ("human", "{input}"),
    ])
    doc_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, doc_chain)


def build_rag_chain(vectorstore):
    """Създава RAG верига с един FAISS vector store (за CLI)."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    return build_rag_chain_with_retriever(retriever)


def answer_chat_only(history: list, message: str) -> str:
    """Отговор само от чата (история + текущ въпрос), без FAISS."""
    from langchain_core.messages import HumanMessage, AIMessage
    llm = get_llm()
    messages = []
    for h in history:
        if h.get("role") == "user":
            messages.append(HumanMessage(content=h["content"]))
        else:
            messages.append(AIMessage(content=h["content"]))
    messages.append(HumanMessage(content=message))
    response = llm.invoke(messages)
    return response.content if hasattr(response, "content") else str(response)


def main():
    if not GOOGLE_API_KEY:
        print("Задайте GOOGLE_API_KEY в .env (взема се от https://aistudio.google.com/apikey)")
        return
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    force_rebuild = "--rebuild" in sys.argv
    print("Индексиране на документи с Google embeddings и FAISS...")
    vectorstore = get_or_build_faiss_index(force_rebuild=force_rebuild)
    chain = build_rag_chain(vectorstore)
    print("Готово. Задайте въпрос (или 'изход' за край).\n")
    while True:
        try:
            question = input("Въпрос: ").strip()
            if not question or question.lower() in ("изход", "exit", "quit"):
                break
            result = chain.invoke({"input": question})
            print("Отговор:", result["answer"], "\n")
        except KeyboardInterrupt:
            break
    print("Довиждане.")


if __name__ == "__main__":
    main()
