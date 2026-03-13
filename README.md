# DocReader AI

RAG приложение с **LangChain**, **Google Gemini** и **FAISS** за качване на документи и отговори на въпроси на база съдържанието им.

## Възможности

- Качване на **PDF**, **DOC/DOCX** и **TXT** през уеб интерфейс
- За всеки документ се създава **отделен FAISS индекс** (`faiss_index/<id>/`)
- Избор на **един или повече индекси** при задаване на въпрос
- **Изтриване** на индекси, които вече не са нужни
- Превключване между **RAG режим** (отговор от документи) и **свободен чат** (само LLM)
- Автоматично **изтриване на оригиналния файл** след индексиране
- **Rate limit защита** -- автоматично retry с backoff при 429 от Google API

## Архитектура

```
Потребител качва PDF/DOCX/TXT
        │
        ▼
  load_single_document()     →  Разделя на chunks (1000 символа, 200 overlap)
        │
        ▼
  Google Embeddings API      →  Превръща всеки chunk в числов вектор
        │
        ▼
  FAISS.from_documents()     →  Записва index.faiss + index.pkl
        │
        ▼
  manifest.json              +=  {"id": "...", "filename": "..."}
```

```
Потребител задава въпрос
        │
        ▼
  Embedding на въпроса       →  Числов вектор
        │
        ▼
  FAISS similarity search    →  Топ 4 най-близки chunk-а от всеки избран индекс
        │
        ▼
  System prompt + context    →  Gemini 2.5 Flash
        │
        ▼
  Отговор на база документите
```

## Технологии

| Компонент | Технология |
|-----------|-----------|
| Embeddings | `gemini-embedding-001` (Google Generative AI) |
| LLM | `gemini-2.5-flash` |
| Векторна база | FAISS (in-memory, записва на диск) |
| Framework | LangChain |
| Уеб сървър | Flask |
| Формати | PDF (pypdf), DOCX (docx2txt), TXT |

## Стартиране

### 1. Виртуална среда и зависимости

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

### 2. API ключ

Вземете ключ от [Google AI Studio](https://aistudio.google.com/apikey) и го сложете в `.env`:

```
GOOGLE_API_KEY=вашият_ключ
```

### 3. Уеб интерфейс

```bash
python app.py
```

Отворете **http://127.0.0.1:5000** в браузъра.

| Действие | Описание |
|----------|----------|
| **Качване** | Избирате PDF, DOC/DOCX или TXT → „Качи документ" |
| **Индексирай** | За всеки файл натискате „Индексирай" -- създава FAISS индекс и изтрива оригинала |
| **Избор на индекси** | Отбелязвате от кои индекси да се теглят данни при чат |
| **Изтриване** | Бутон за премахване на ненужен индекс |
| **Чат** | Toggle „От индекси" вкл. = RAG, изкл. = свободен чат с LLM |

### 4. CLI режим (опционално)

```bash
python document_qa.py
```

Сложете файлове в `docs/`, стартирайте и задавайте въпроси в конзолата. За преиндексиране: `python document_qa.py --rebuild`.

## Структура на проекта

```
document_reader/
├── app.py                 # Flask уеб сървър
├── document_qa.py         # RAG логика (loaders, embeddings, chains)
├── requirements.txt       # Зависимости
├── .env                   # GOOGLE_API_KEY
├── docs/                  # Временна папка за качени файлове
├── faiss_index/           # FAISS индекси + manifest.json
│   ├── manifest.json
│   └── <index_id>/
│       ├── index.faiss
│       └── index.pkl
├── templates/
│   └── index.html         # HTML шаблон
└── static/
    ├── style.css           # Стилове
    └── app.js              # Frontend логика
```

## Отстраняване на проблеми

**Encoding грешка (ascii/unicode):** Стартирайте с UTF-8 режим:
```bash
# Windows PowerShell
$env:PYTHONUTF8=1; python app.py

# Windows CMD
set PYTHONUTF8=1 && python app.py

# Linux/macOS
PYTHONUTF8=1 python app.py
```

**Rate limit (429 RESOURCE_EXHAUSTED):** Вграден е автоматичен retry -- при 429 чака и опитва пак до 6 пъти. При безплатен план лимитът е 100 заявки/минута.
