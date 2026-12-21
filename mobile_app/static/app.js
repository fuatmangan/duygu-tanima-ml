(() => {
  const REQUEST_TIMEOUT_MS = 15000;
  const CARD_CACHE_KEY = "duygu_tanima_model_card_v1";

  const statusBadge = document.getElementById("statusBadge");
  const offlineBanner = document.getElementById("offlineBanner");

  const previewEmpty = document.getElementById("previewEmpty");
  const previewImage = document.getElementById("previewImage");
  const btnCamera = document.getElementById("btnCamera");
  const btnGallery = document.getElementById("btnGallery");
  const inputCamera = document.getElementById("inputCamera");
  const inputGallery = document.getElementById("inputGallery");

  const loadingCard = document.getElementById("loadingCard");
  const errorCard = document.getElementById("errorCard");
  const resultCard = document.getElementById("resultCard");
  const resultEmoji = document.getElementById("resultEmoji");
  const resultEmotion = document.getElementById("resultEmotion");
  const resultConfidence = document.getElementById("resultConfidence");
  const resultSub = document.getElementById("resultSub");
  const lowConfWarning = document.getElementById("lowConfWarning");
  const probBars = document.getElementById("probBars");

  const cardLoading = document.getElementById("cardLoading");
  const cardError = document.getElementById("cardError");
  const cardContent = document.getElementById("cardContent");

  const cameraModal = document.getElementById("cameraModal");
  const cameraVideo = document.getElementById("cameraVideo");
  const btnCloseCamera = document.getElementById("btnCloseCamera");
  const btnCapture = document.getElementById("btnCapture");

  let activeStream = null;
  let currentPreviewUrl = null;
  let modelCardLoaded = false;

  // Register Service Worker for PWA shell caching
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("/static/sw.js").catch(() => {});
    });
  }

  function updateOnlineStatus() {
    const online = navigator.onLine;
    statusBadge.textContent = online ? "Çevrimiçi" : "Çevrimdışı";
    statusBadge.classList.toggle("online", online);
    statusBadge.classList.toggle("offline", !online);
    offlineBanner.classList.toggle("hidden", online);
  }

  window.addEventListener("online", updateOnlineStatus);
  window.addEventListener("offline", updateOnlineStatus);
  updateOnlineStatus();

  // Tab navigation
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.dataset.target;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".screen").forEach((s) => s.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(targetId).classList.add("active");
      if (targetId === "screen-card" && !modelCardLoaded) {
        loadModelCard();
      }
    });
  });

  function showError(msg) {
    errorCard.textContent = msg;
    errorCard.classList.remove("hidden");
  }

  function hideError() {
    errorCard.classList.add("hidden");
    errorCard.textContent = "";
  }

  function setLoading(isLoading) {
    loadingCard.classList.toggle("hidden", !isLoading);
    btnCamera.disabled = isLoading;
    btnGallery.disabled = isLoading;
  }

  function setPreview(blob) {
    if (currentPreviewUrl) URL.revokeObjectURL(currentPreviewUrl);
    currentPreviewUrl = URL.createObjectURL(blob);
    previewImage.src = currentPreviewUrl;
    previewImage.classList.remove("hidden");
    previewEmpty.classList.add("hidden");
  }

  function stopCamera() {
    if (activeStream) {
      activeStream.getTracks().forEach((t) => t.stop());
      activeStream = null;
    }
    cameraVideo.srcObject = null;
    cameraModal.classList.add("hidden");
  }

  btnCloseCamera.addEventListener("click", stopCamera);

  btnCamera.addEventListener("click", async () => {
    hideError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      inputCamera.click();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user" },
        audio: false,
      });
      activeStream = stream;
      cameraVideo.srcObject = stream;
      cameraModal.classList.remove("hidden");
    } catch (err) {
      if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
        showError("Kamera izni reddedildi. Tarayıcı ayarlarından kamera iznini açın veya 'Galeriden Seç' butonunu kullanın.");
      } else if (err && err.name === "NotFoundError") {
        inputCamera.click();
      } else {
        showError("Kameraya erişilemedi. Lütfen 'Galeriden Seç' butonunu veya sistem kamerasını deneyin.");
      }
    }
  });

  btnCapture.addEventListener("click", () => {
    if (!cameraVideo.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = cameraVideo.videoWidth;
    canvas.height = cameraVideo.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(cameraVideo, 0, 0, canvas.width, canvas.height);
    stopCamera();
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          showError("Fotoğraf yakalanamadı, lütfen tekrar deneyin.");
          return;
        }
        analyzeFile(blob, "kamera.jpg");
      },
      "image/jpeg",
      0.92
    );
  });

  btnGallery.addEventListener("click", () => {
    hideError();
    inputGallery.click();
  });

  inputCamera.addEventListener("change", () => {
    const file = inputCamera.files && inputCamera.files[0];
    inputCamera.value = "";
    if (file) analyzeFile(file, file.name || "kamera.jpg");
  });

  inputGallery.addEventListener("change", () => {
    const file = inputGallery.files && inputGallery.files[0];
    inputGallery.value = "";
    if (file) analyzeFile(file, file.name || "galeri.jpg");
  });

  async function analyzeFile(fileOrBlob, filename) {
    hideError();
    resultCard.classList.add("hidden");
    setPreview(fileOrBlob);

    if (!navigator.onLine) {
      showError("Çevrimdışı görünüyorsunuz. Tahmin yapabilmek için internet veya yerel sunucu bağlantısı gereklidir.");
      return;
    }

    setLoading(true);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const formData = new FormData();
      formData.append("file", fileOrBlob, filename);

      const resp = await fetch("/predict", {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });

      if (!resp.ok) {
        let detail = `Sunucu hatası (${resp.status})`;
        try {
          const errJson = await resp.json();
          if (errJson && errJson.detail) detail = errJson.detail;
        } catch (_) {}
        showError(detail);
        return;
      }

      const data = await resp.json();
      if (!data.face_detected) {
        showError(
          data.message ||
            "Fotoğrafta yüz tespit edilemedi. Daha net ve aydınlık bir yüz fotoğrafı deneyin."
        );
        return;
      }

      renderResult(data);
    } catch (err) {
      if (err && err.name === "AbortError") {
        showError("Sunucu yanıt vermedi (zaman aşımı). Bağlantınızı kontrol edip tekrar deneyin.");
      } else {
        showError("Sunucuya bağlanılamadı. Çevrimdışı olabilirsiniz veya sunucu uyku modundan uyanıyor olabilir; birkaç saniye sonra tekrar deneyin.");
      }
    } finally {
      clearTimeout(timer);
      setLoading(false);
    }
  }

  function renderResult(data) {
    resultEmoji.textContent = data.emoji || "😐";
    resultEmotion.textContent = data.emotion_tr || data.emotion;
    resultConfidence.textContent = `%${Number(data.confidence_percent).toFixed(1)}`;

    const timing = data.timing_ms || {};
    resultSub.textContent = `Çıkarım: ${timing.inference_ms ?? "-"} ms · Yüz algılama: ${timing.extract_ms ?? "-"} ms · Toplam: ${timing.total_ms ?? "-"} ms`;

    if (data.low_confidence) {
      lowConfWarning.textContent = `⚠️ ${data.warning || "Sonuç belirsiz, daha net ve aydınlık bir yüz fotoğrafı deneyin."}`;
      lowConfWarning.classList.remove("hidden");
    } else {
      lowConfWarning.classList.add("hidden");
    }

    probBars.innerHTML = "";
    (data.probabilities || []).forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "prob-row";

      const name = document.createElement("span");
      name.className = "prob-name";
      name.textContent = `${item.emoji} ${item.label_tr}`;

      const track = document.createElement("div");
      track.className = "prob-track";

      const fill = document.createElement("div");
      fill.className = `prob-fill${idx === 0 ? " top" : ""}`;
      fill.style.width = `${Math.max(0, Math.min(100, Number(item.percent)))}%`;
      track.appendChild(fill);

      const pct = document.createElement("span");
      pct.className = "prob-pct";
      pct.textContent = `%${Number(item.percent).toFixed(1)}`;

      row.append(name, track, pct);
      probBars.appendChild(row);
    });

    resultCard.classList.remove("hidden");
  }

  function esc(val) {
    const div = document.createElement("div");
    div.textContent = val == null ? "-" : String(val);
    return div.innerHTML;
  }

  function fmt(val, digits = 3) {
    return typeof val === "number" ? val.toFixed(digits) : "-";
  }

  function renderModelCard(card) {
    const hm = card.headline_metrics || {};
    const ds = card.dataset || {};
    const rt = card.runtime || {};
    const isOnline = navigator.onLine;

    const compRows = (card.model_comparison || [])
      .map(
        (r) => `
        <tr class="${r.is_exported ? "highlight" : ""}">
          <td>${esc(r.name)}${r.is_exported ? " ★" : ""}</td>
          <td>${r.cv_f1_mean != null ? `${fmt(r.cv_f1_mean)} ± ${fmt(r.cv_f1_std)}` : "-"}</td>
          <td>${r.test_f1 != null ? fmt(r.test_f1) : "-"}</td>
          <td>${r.test_acc != null ? fmt(r.test_acc) : "-"}</td>
          <td>${r.train_time_sec != null ? `${fmt(r.train_time_sec, 1)}s` : "-"}</td>
        </tr>`
      )
      .join("");

    const limItems = (card.measured_limitations || [])
      .map((l) => `<li>${esc(l)}</li>`)
      .join("");

    const prohItems = (card.prohibited_uses || [])
      .map((p) => `<li>${esc(p)}</li>`)
      .join("");

    const featItems = (card.top_features || [])
      .map((f) => `<li><strong>${esc(f.feature)}</strong> (Macro F1 düşüşü: ${fmt(f.importance_mean, 4)})</li>`)
      .join("");

    cardContent.innerHTML = `
      <div class="card">
        <h2 class="mc-title">Uygulama Amacı</h2>
        <p class="mc-text">${esc(card.purpose)}</p>
      </div>

      <div class="card">
        <h2 class="mc-title">Başarım Özeti (${esc(hm.exported_model)})</h2>
        <div class="metric-grid">
          <div class="metric-box">
            <div class="metric-label">CV Macro F1 (ort ± ss)</div>
            <div class="metric-value">${fmt(hm.cv_f1_macro_mean)} ± ${fmt(hm.cv_f1_macro_std)}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Test Macro F1 (tekil)</div>
            <div class="metric-value">${fmt(hm.test_f1_macro)}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Test Accuracy</div>
            <div class="metric-value">${fmt(hm.test_accuracy)}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Dummy Test Macro F1</div>
            <div class="metric-value">${fmt(hm.dummy_most_frequent_test_f1)} / ${fmt(hm.dummy_stratified_test_f1)}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Macro ROC-AUC</div>
            <div class="metric-value">${fmt(hm.macro_roc_auc)}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Macro PR-AP</div>
            <div class="metric-value">${fmt(hm.macro_pr_ap)}</div>
          </div>
        </div>
        <div class="mc-table-wrap">
          <table class="mc-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>CV F1</th>
                <th>Test F1</th>
                <th>Test Acc</th>
                <th>Süre</th>
              </tr>
            </thead>
            <tbody>${compRows}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2 class="mc-title">Veri Seti Özeti</h2>
        <ul class="mc-list">
          <li><strong>Kaynak:</strong> ${esc(ds.name)}</li>
          <li><strong>Ham / Yüz Tespit Edilen / Elenen:</strong> ${esc(ds.raw_total)} / ${esc(ds.extracted_total)} / ${esc(ds.dropped_total)} (%${esc(ds.detection_rate_pct)} tespit)</li>
          <li><strong>Bölme:</strong> Eğitim ${esc(ds.train_rows)} (%80) / Test ${esc(ds.test_rows)} (%20, tabakalı)</li>
          <li><strong>Öznitelik Sayısı:</strong> ${esc(rt.feature_count)} sayısal yüz özelliği</li>
          <li><strong>Lisans/Etik:</strong> ${esc(ds.license_and_ethics)}</li>
        </ul>
      </div>

      <div class="card">
        <h2 class="mc-title">Bilinen ve Ölçülmüş Sınırlılıklar</h2>
        <ul class="mc-list">${limItems}</ul>
        <p class="mc-text" style="margin-top:10px;"><strong>Veri Kayması Riski:</strong> ${esc(card.domain_shift_risk)}</p>
      </div>

      <div class="card">
        <h2 class="mc-title">En Etkili Öznitelikler (Permütasyon Önemi)</h2>
        <ul class="mc-list">${featItems}</ul>
      </div>

      <div class="card">
        <h2 class="mc-title">Kullanılmaması Gereken Durumlar</h2>
        <ul class="mc-list">${prohItems}</ul>
      </div>

      <div class="card">
        <h2 class="mc-title">Çalışma Durumu ve Gizlilik</h2>
        <ul class="mc-list">
          <li><strong>Bağlantı:</strong> ${isOnline ? "Çevrimiçi (Sunucu API aktif)" : "Çevrimdışı (Tahmin için bağlantı gerekli)"}</li>
          <li><strong>Model Paketi:</strong> ${esc(rt.exported_model)} (ONNX, ${esc(rt.onnx_size_kb)} KB, ${esc(rt.hardware)})</li>
          <li><strong>Gizlilik:</strong> ${esc(card.privacy_note)}</li>
        </ul>
      </div>
    `;
    cardLoading.classList.add("hidden");
    cardError.classList.add("hidden");
    cardContent.classList.remove("hidden");
    modelCardLoaded = true;
  }

  async function loadModelCard() {
    cardLoading.classList.remove("hidden");
    cardError.classList.add("hidden");
    try {
      const resp = await fetch("/api/model-card");
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      try {
        localStorage.setItem(CARD_CACHE_KEY, JSON.stringify(data));
      } catch (_) {}
      renderModelCard(data);
    } catch (_) {
      const cached = (() => {
        try {
          return JSON.parse(localStorage.getItem(CARD_CACHE_KEY) || "null");
        } catch (e) {
          return null;
        }
      })();
      if (cached) {
        renderModelCard(cached);
        cardError.textContent = "Sunucuya ulaşılamadı; önbellekteki son Model Kartı gösteriliyor.";
        cardError.classList.remove("hidden");
      } else {
        cardLoading.classList.add("hidden");
        cardError.textContent = "Model Kartı yüklenemedi. İnternet bağlantınızı kontrol edin.";
        cardError.classList.remove("hidden");
      }
    }
  }
})();
