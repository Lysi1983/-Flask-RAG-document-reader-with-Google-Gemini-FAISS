"""
Flask приложение: качване на документи, обработка в FAISS, чат с отметка.
"""
import os
from pathlib import Path

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from document_qa import (
    DOCS_DIR,
    GOOGLE_API_KEY,
    answer_chat_only,
    create_index_for_document,
    delete_index,
    get_rag_chain_for_indexes,
    list_indexes,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB
ALLOWED_EXTENSIONS = {"pdf", "txt", "docx", "doc"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def list_docs():
    """Списък с файлове в docs/ (.pdf, .txt, .docx, .doc)."""
    if not DOCS_DIR.exists():
        return []
    return [
        f.name
        for f in DOCS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in (".pdf", ".txt", ".docx", ".doc")
    ]


@app.route("/")
def index():
    return render_template("index.html", files=list_docs(), indexes=list_indexes())


@app.route("/upload", methods=["POST"])
def upload():
    if "document" not in request.files:
        return jsonify({"ok": False, "error": "Няма избран файл"}), 400
    f = request.files["document"]
    if not f or not f.filename:
        return jsonify({"ok": False, "error": "Няма избран файл"}), 400
    if not allowed_file(f.filename):
        return jsonify({"ok": False, "error": "Разрешени са само .pdf, .txt и .docx"}), 400
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    filename = secure_filename(f.filename)
    filepath = DOCS_DIR / filename
    f.save(str(filepath))
    return jsonify({"ok": True, "filename": filename, "files": list_docs()})


@app.route("/indexes")
def get_indexes():
    return jsonify({"ok": True, "indexes": list_indexes()})


@app.route("/process", methods=["POST"])
def process():
    """Създава нов индекс за един документ (от docs/)."""
    data = request.get_json() or {}
    filename = data.get("filename") or request.form.get("filename")
    if not filename:
        return jsonify({"ok": False, "error": "Липсва име на файл"}), 400
    filename = secure_filename(filename)
    filepath = DOCS_DIR / filename
    if not filepath.is_file():
        return jsonify({"ok": False, "error": "Файлът не съществува"}), 404
    try:
        index_id, num_chunks = create_index_for_document(filepath)
        filepath.unlink(missing_ok=True)
        return jsonify({
            "ok": True,
            "filename": filename,
            "index_id": index_id,
            "chunks": num_chunks,
            "indexes": list_indexes(),
            "files": list_docs(),
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/indexes/<index_id>", methods=["DELETE"])
def remove_index(index_id):
    if delete_index(index_id):
        return jsonify({"ok": True, "indexes": list_indexes()})
    return jsonify({"ok": False, "error": "Индексът не е намерен"}), 404


@app.route("/chat", methods=["POST"])
def chat():
    if not GOOGLE_API_KEY:
        return jsonify({"ok": False, "error": "Липсва GOOGLE_API_KEY"}), 500
    data = request.get_json() or {}
    message = (data.get("message") or "").strip()
    use_faiss = data.get("use_faiss", True)
    index_ids = data.get("index_ids") or []
    history = data.get("history") or []
    if not message:
        return jsonify({"ok": False, "error": "Празно съобщение"}), 400
    try:
        if use_faiss:
            if not index_ids:
                return jsonify({"ok": False, "error": "Изберете поне един индекс за отговор от документи."}), 400
            chain = get_rag_chain_for_indexes(index_ids)
            result = chain.invoke({"input": message})
            answer = result["answer"]
        else:
            answer = answer_chat_only(history, message)
        return jsonify({"ok": True, "answer": answer})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    app.run(debug=os.getenv("FLASK_DEBUG", "false").lower() == "true", port=5000)
