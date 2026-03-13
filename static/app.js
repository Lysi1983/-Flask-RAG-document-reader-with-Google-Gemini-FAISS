(function () {
  const uploadForm = document.getElementById("upload-form");
  const fileInput = document.getElementById("file-input");
  const uploadStatus = document.getElementById("upload-status");
  const filesList = document.getElementById("files-list");
  const processStatus = document.getElementById("process-status");
  const indexesList = document.getElementById("indexes-list");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const chatMessages = document.getElementById("chat-messages");
  const chatError = document.getElementById("chat-error");
  const useFaissCheckbox = document.getElementById("use-faiss");

  let chatHistory = [];

  function setStatus(el, text, isError) {
    el.textContent = text || "";
    el.className = "status" + (isError ? " error" : text ? " success" : "");
  }

  function escapeHtml(s) {
    const div = document.createElement("div");
    div.textContent = s;
    return div.innerHTML;
  }

  function addFileRow(filename) {
    const li = document.createElement("li");
    li.innerHTML =
      '<span class="item-name">' +
      escapeHtml(filename) +
      '</span><button type="button" class="btn btn-sm btn-process" data-filename="' +
      escapeHtml(filename) +
      '">Индексирай</button>';
    filesList.appendChild(li);
  }

  function refreshFilesList(files) {
    filesList.innerHTML = "";
    (files || []).forEach(addFileRow);
  }

  function addIndexRow(idx) {
    const li = document.createElement("li");
    li.className = "index-row";
    li.innerHTML =
      '<label class="index-label">' +
      '<input type="checkbox" class="index-checkbox" value="' + escapeHtml(idx.id) + '" />' +
      '<span class="item-name">' + escapeHtml(idx.filename) + "</span>" +
      "</label>" +
      '<button type="button" class="btn btn-sm btn-danger" data-index-id="' + escapeHtml(idx.id) + '" title="Изтрий">' +
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>' +
      "</button>";
    indexesList.appendChild(li);
  }

  function refreshIndexesList(indexes) {
    indexesList.innerHTML = "";
    (indexes || []).forEach(addIndexRow);
  }

  async function fetchIndexes() {
    try {
      const r = await fetch("/indexes");
      const data = await r.json();
      if (data.ok && data.indexes) refreshIndexesList(data.indexes);
    } catch (e) {}
  }

  uploadForm.addEventListener("submit", async function (e) {
    e.preventDefault();
    if (!fileInput.files.length) {
      setStatus(uploadStatus, "Избери файл.", true);
      return;
    }
    const formData = new FormData();
    formData.append("document", fileInput.files[0]);
    setStatus(uploadStatus, "Качване...");
    try {
      const r = await fetch("/upload", { method: "POST", body: formData });
      const data = await r.json();
      if (data.ok) {
        setStatus(uploadStatus, "Файлът е качен: " + data.filename);
        if (data.files) refreshFilesList(data.files);
        fileInput.value = "";
      } else {
        setStatus(uploadStatus, data.error || "Грешка при качване", true);
      }
    } catch (err) {
      setStatus(uploadStatus, "Грешка: " + err.message, true);
    }
  });

  fileInput.addEventListener("change", function () {
    const name = fileInput.files[0]?.name;
    uploadForm.querySelector(".file-text").textContent = name ? name : "Избери PDF, DOC/DOCX или TXT";
  });

  async function processFile(filename) {
    setStatus(processStatus, "Създаване на индекс...");
    try {
      const r = await fetch("/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: filename }),
      });
      const data = await r.json();
      if (data.ok) {
        setStatus(processStatus, "Индекс създаден: " + data.chunks + " фрагмента. Файлът е изтрит от docs/.");
        if (data.indexes) refreshIndexesList(data.indexes);
        else fetchIndexes();
        if (data.files) refreshFilesList(data.files);
      } else {
        setStatus(processStatus, data.error || "Грешка", true);
      }
    } catch (err) {
      setStatus(processStatus, "Грешка: " + err.message, true);
    }
  }

  filesList.addEventListener("click", function (e) {
    const btn = e.target.closest(".btn-process");
    if (btn) processFile(btn.dataset.filename);
  });

  indexesList.addEventListener("click", function (e) {
    const btn = e.target.closest(".btn-danger");
    if (!btn) return;
    const id = btn.dataset.indexId;
    if (!id) return;
    fetch("/indexes/" + encodeURIComponent(id), { method: "DELETE" })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data.ok && data.indexes) refreshIndexesList(data.indexes);
      });
  });

  function getSelectedIndexIds() {
    const checkboxes = document.querySelectorAll(".index-checkbox:checked");
    return Array.from(checkboxes).map(function (cb) { return cb.value; });
  }

  function appendMessage(role, content) {
    const empty = chatMessages.querySelector(".chat-empty");
    if (empty) empty.remove();
    const div = document.createElement("div");
    div.className = "msg " + role;
    div.innerHTML = '<span class="role">' + (role === "user" ? "Вие" : "Асистент") + "</span><div>" + escapeHtml(content).replace(/\n/g, "<br>") + "</div>";
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  chatForm.addEventListener("submit", async function (e) {
    e.preventDefault();
    const message = chatInput.value.trim();
    if (!message) return;
    chatError.textContent = "";
    appendMessage("user", message);
    chatHistory.push({ role: "user", content: message });
    chatInput.value = "";

    const useFaiss = useFaissCheckbox.checked;
    const indexIds = useFaiss ? getSelectedIndexIds() : [];

    if (useFaiss && indexIds.length === 0) {
      chatError.textContent = "Изберете поне един индекс за отговор от документи.";
      chatHistory.pop();
      return;
    }

    try {
      const r = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: message,
          use_faiss: useFaiss,
          index_ids: indexIds,
          history: useFaiss ? [] : chatHistory.slice(0, -1),
        }),
      });
      const data = await r.json();
      if (data.ok) {
        appendMessage("assistant", data.answer);
        chatHistory.push({ role: "assistant", content: data.answer });
      } else {
        chatError.textContent = data.error || "Грешка при отговор";
        chatHistory.pop();
      }
    } catch (err) {
      chatError.textContent = "Грешка: " + err.message;
      chatHistory.pop();
    }
  });
})();
