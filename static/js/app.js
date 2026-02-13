(function () {
  "use strict";

  const video = document.getElementById("video");
  const canvas = document.getElementById("canvas");
  const ctx = canvas ? canvas.getContext("2d") : null;
  const btnCam = document.getElementById("btn-cam");
  const btnStop = document.getElementById("btn-stop");
  const btnTts = document.getElementById("btn-tts");
  const camSection = document.getElementById("cam-section");
  const camStatus = document.getElementById("cam-status");
  const outputText = document.getElementById("output-text");
  const outputConf = document.getElementById("output-confidence");
  const outputBox = document.getElementById("output-box");
  const langSelect = document.getElementById("lang");
  const sentenceBox = document.getElementById("sentence-box");
  const btnSpeakSentence = document.getElementById("btn-speak-sentence");
  const btnClearSentence = document.getElementById("btn-clear-sentence");
  const btnFormSentence = document.getElementById("btn-form-sentence");

  // Camera only works over HTTPS or localhost (secure context)
  function canUseCamera() {
    if (!window.isSecureContext) return false;
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") return false;
    return true;
  }

  let stream = null;
  let animationId = null;
  let lastSign = null;
  let lastConf = 0;
  const SEND_INTERVAL_MS = 150;
  const MIN_CONF = 0.45;
  let lastSendTime = 0;
  const SMOOTH_COUNT = 4;
  let recentPredictions = [];
  let sentenceWords = [];
  let logicalSentence = null;
  let lastAddedSign = null;

  function setStatus(msg) {
    camStatus.textContent = msg;
  }

  function getLang() {
    return langSelect.value || "en";
  }

  function showOutput(sign, confidence) {
    const lang = getLang();
    const display = typeof getDisplaySign !== "undefined" ? getDisplaySign(sign, lang) : sign;
    outputText.textContent = display || "—";
    outputText.classList.toggle("pop", !!sign && sign !== lastSign);
    if (sign && sign !== lastAddedSign && confidence >= MIN_CONF) {
      sentenceWords.push(display);
      lastAddedSign = sign;
      logicalSentence = null;
      updateSentenceDisplay();
    }
    if (!sign) lastAddedSign = null;
    lastSign = sign;
    lastConf = confidence;
    if (confidence > 0) {
      outputConf.textContent = "Confidence: " + Math.round(confidence * 100) + "%";
      outputConf.removeAttribute("aria-hidden");
    } else {
      outputConf.textContent = "";
      outputConf.setAttribute("aria-hidden", "true");
    }
  }

  function doSpeak(text, langCode) {
    if (!text || !text.trim()) return;
    if (!window.speechSynthesis) return;
    var ttsLang = typeof getTTSLang !== "undefined" ? getTTSLang(langCode) : "en-IN";
    window.speechSynthesis.cancel();
    var u = new SpeechSynthesisUtterance(text.trim());
    u.lang = ttsLang;
    u.rate = 0.92;
    u.volume = 1;
    u.pitch = 1;
    function speakNow() {
      var voices = window.speechSynthesis.getVoices();
      var preferred = voices.filter(function (v) { return v.lang === ttsLang || (v.lang && v.lang.startsWith(ttsLang.split("-")[0])); })[0];
      if (preferred) u.voice = preferred;
      try {
        window.speechSynthesis.speak(u);
      } catch (e) {
        u.lang = "en-IN";
        window.speechSynthesis.speak(u);
      }
    }
    setTimeout(speakNow, 150);
  }

  function speakCurrent() {
    var text = outputText.textContent;
    if (!text || text === "—") return;
    doSpeak(text, getLang());
  }

  function updateSentenceDisplay() {
    if (!sentenceBox) return;
    var s = logicalSentence != null ? logicalSentence : (sentenceWords.length ? sentenceWords.join(" ") : "");
    sentenceBox.textContent = s || "—";
    sentenceBox.classList.toggle("empty", !s);
  }

  function formSentence() {
    if (sentenceWords.length === 0) return;
    btnFormSentence.disabled = true;
    btnFormSentence.textContent = "…";
    fetch("/api/make_sentence", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ words: sentenceWords, lang: getLang() }),
    })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        logicalSentence = data.sentence || sentenceWords.join(" ");
        updateSentenceDisplay();
      })
      .catch(function () {
        logicalSentence = sentenceWords.join(" ");
        updateSentenceDisplay();
      })
      .finally(function () {
        btnFormSentence.disabled = false;
        btnFormSentence.textContent = "Form sentence";
      });
  }

  function speakSentence() {
    var s = logicalSentence != null ? logicalSentence : sentenceWords.join(" ");
    if (!s || !s.trim()) return;
    doSpeak(s, getLang());
  }

  function clearSentence() {
    sentenceWords = [];
    logicalSentence = null;
    lastAddedSign = null;
    updateSentenceDisplay();
  }

  function captureAndSend() {
    if (!stream || !video.videoWidth) return;
    const now = Date.now();
    if (now - lastSendTime < SEND_INTERVAL_MS) return;
    lastSendTime = now;

    const w = video.videoWidth;
    const h = video.videoHeight;
    const offscreen = document.createElement("canvas");
    offscreen.width = w;
    offscreen.height = h;
    offscreen.getContext("2d").drawImage(video, 0, 0);
    const dataUrl = offscreen.toDataURL("image/jpeg", 0.85);

    fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
    })
      .then((r) => r.json())
      .then((data) => {
        if (data.error) {
          setStatus("Error: " + data.error);
          return;
        }
        const sign = data.sign || null;
        const conf = data.confidence || 0;
        recentPredictions.push({ sign, conf });
        if (recentPredictions.length > SMOOTH_COUNT) recentPredictions.shift();
        const bySign = {};
        recentPredictions.forEach((p) => {
          if (p.sign && p.conf >= MIN_CONF) {
            bySign[p.sign] = (bySign[p.sign] || 0) + 1;
          }
        });
        let best = null;
        let bestCount = 0;
        Object.keys(bySign).forEach((s) => {
          if (bySign[s] > bestCount) {
            bestCount = bySign[s];
            best = s;
          }
        });
        const smoothConf = recentPredictions
          .filter((p) => p.sign === best)
          .reduce((a, p) => a + p.conf, 0) / (bestCount || 1);
        showOutput(best, best ? smoothConf : 0);
      })
      .catch(() => setStatus("Network error"));
  }

  function drawOverlay() {
    if (!ctx || !canvas.width || !canvas.height) return;
    ctx.save();
    ctx.font = "bold 32px DM Sans, system-ui, sans-serif";
    ctx.fillStyle = "rgba(30, 58, 95, 0.9)";
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2;
    const text = outputText.textContent;
    if (text && text !== "—") {
      const x = 20;
      const y = 50;
      ctx.strokeText(text, x, y);
      ctx.fillText(text, x, y);
    }
    ctx.restore();
  }

  function tick() {
    if (!stream || !video || !video.videoWidth) return;
    captureAndSend();
    if (!canvas || !ctx) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);
    drawOverlay();
    animationId = requestAnimationFrame(tick);
  }

  function startCamera() {
    if (stream) return;
    if (!canUseCamera()) {
      setStatus("Camera needs a secure page. Please open this site at: http://127.0.0.1:5000 (do not use file://).");
      return;
    }
    if (!video || !camStatus) return;
    setStatus("Requesting camera permission… Allow when the browser asks.");
    // Scroll so user sees the camera area and permission prompt
    if (camSection) camSection.scrollIntoView({ behavior: "smooth", block: "center" });
    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480 }, audio: false })
      .then((s) => {
        stream = s;
        video.srcObject = s;
        video.onloadedmetadata = function onMeta() {
          video.play().then(function () {
            setStatus("Show your hand(s) — A–Z or 0–9");
            recentPredictions = [];
            lastSign = null;
            showOutput(null, 0);
            animationId = requestAnimationFrame(tick);
          }).catch(function () {
            setStatus("Video play failed — try clicking the page first.");
            animationId = requestAnimationFrame(tick);
          });
        };
        video.onerror = function () {
          setStatus("Video error. Try another browser or allow camera.");
        };
      })
      .catch((err) => {
        var msg = err.message || err.name || "Permission denied";
        if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
          msg = "Camera blocked. Please allow camera access for this site and try again.";
        } else if (err.name === "NotFoundError") {
          msg = "No camera found. Connect a camera and refresh.";
        }
        setStatus("Camera error: " + msg);
        camStatus.setAttribute("role", "alert");
      });
  }

  function stopCamera() {
    if (animationId) {
      cancelAnimationFrame(animationId);
      animationId = null;
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    video.srcObject = null;
    camSection.classList.add("hidden");
    btnCam.focus();
  }

  btnCam.addEventListener("click", function () {
    if (!camSection || !camStatus) return;
    camSection.classList.remove("hidden");
    camStatus.setAttribute("role", "status");
    camStatus.textContent = "Opening…";
    startCamera();
  });

  btnStop.addEventListener("click", stopCamera);

  btnTts.addEventListener("click", speakCurrent);

  if (btnFormSentence) btnFormSentence.addEventListener("click", formSentence);
  if (btnSpeakSentence) btnSpeakSentence.addEventListener("click", speakSentence);
  if (btnClearSentence) btnClearSentence.addEventListener("click", clearSentence);

  langSelect.addEventListener("change", function () {
    if (lastSign) {
      const lang = getLang();
      const display = typeof getDisplaySign !== "undefined" ? getDisplaySign(lastSign, lang) : lastSign;
      outputText.textContent = display;
    }
  });

  showOutput(null, 0);
  updateSentenceDisplay();

  // Show warning if camera won't work (e.g. file:// or no getUserMedia)
  (function initCameraWarning() {
    var warning = document.getElementById("secure-warning");
    if (!warning) return;
    if (!window.isSecureContext || !navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      warning.classList.remove("hidden");
    }
  })();
})();
