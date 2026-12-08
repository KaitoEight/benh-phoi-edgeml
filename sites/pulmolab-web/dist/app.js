'use strict';

// -------------------------------------------------------------
// PulmoLab Web — Client-side AI Inference & Heatmap Localization
// Supports: MobileNetV2 Float32, MobileNetV2 INT8 & WASM Baseline
// -------------------------------------------------------------

const $ = id => document.getElementById(id);

const CLASS_LABELS = {
  bacteria: 'Viêm phổi do Vi khuẩn (Bacteria)',
  normal: 'Phổi Bình thường (Normal)',
  virus: 'Viêm phổi do Virus (Virus)'
};

const CLASS_SHORT_NAMES = {
  bacteria: 'Vi khuẩn',
  normal: 'Bình thường',
  virus: 'Virus'
};

const MODEL_CONFIGS = {
  mobilenetv2_float32: {
    name: 'MobileNetV2 Float32',
    accuracyBadge: '80.25%',
    type: 'tflite',
    file: 'model_float32.tflite',
    badgeText: 'MobileNetV2 · 80.25%',
    infoText: 'RGB 96×96 · WebAssembly SIMD · Độ trễ ~20 ms',
    order: ['bacteria', 'normal', 'virus']
  },
  mobilenetv2_int8: {
    name: 'MobileNetV2 INT8 Quantized',
    accuracyBadge: '51.71%',
    type: 'tflite',
    file: 'model_int8.tflite',
    badgeText: 'MobileNetV2 INT8 · 51.71%',
    infoText: 'RGB 96×96 · Lượng tử hóa INT8 (728 KB)',
    order: ['bacteria', 'normal', 'virus']
  },
  baseline_wasm: {
    name: 'Edge Impulse WASM Baseline',
    accuracyBadge: '47.60%',
    type: 'wasm',
    file: 'edge-impulse-standalone.wasm',
    badgeText: 'Baseline WASM · 47.60%',
    infoText: 'Grayscale 160×120 · Mô hình đối chứng ban đầu (47.60%)',
    order: ['bacteria', 'normal', 'virus']
  }
};

// Global state
let currentModelKey = 'mobilenetv2_float32';
let loadedTfliteModels = {}; // Cache loaded TFLite models
let wasmWorker = null;
let wasmReady = false;
let engineReady = false;
let busy = false;
let imageReady = false;
let imageName = '';
let currentResult = null;
let sessionHistory = [];
let requestId = 0;
let imageVersion = 0;
let inferenceTimer = null;
let imageValidationResult = { valid: true };
let forceAnalyzeOOD = false;

// Tab View navigation
function showView(view) {
  document.querySelectorAll('.view').forEach(el => el.hidden = el.id !== 'view-' + view);
  document.querySelectorAll('.nav').forEach(el => el.classList.toggle('active', el.dataset.view === view));
  if (view === 'history') renderHistory();
}
document.querySelectorAll('[data-view]').forEach(el => el.addEventListener('click', () => showView(el.dataset.view)));

// UI State controls
function updateControls() {
  const isBlockedByOOD = imageReady && !imageValidationResult.valid && !forceAnalyzeOOD;
  const canAnalyze = engineReady && imageReady && !busy;

  $('analyze').disabled = !canAnalyze || isBlockedByOOD;
  if (isBlockedByOOD) {
    $('analyze').textContent = 'Ảnh không đạt chuẩn ⚠️';
  } else {
    $('analyze').textContent = busy ? 'Đang phân tích…' : 'Phân tích ảnh →';
  }

  $('replace').disabled = busy;
  $('zoom').disabled = !imageReady || busy;
  $('choose-file').disabled = busy;
  document.querySelectorAll('.sample').forEach(el => el.disabled = busy);
  $('export-json').disabled = !currentResult || busy;
  $('print').disabled = !currentResult || busy;
  $('model-choice').disabled = busy;
  $('toggle-heatmap-btn').disabled = !currentResult || currentResult.top === 'normal' || busy;
}

function showError(msg) {
  $('error').textContent = msg;
  $('error').hidden = false;
}

function clearError() {
  $('error').hidden = true;
  $('error').textContent = '';
}

function setEngineStatus(text, isReady) {
  const el = $('engine-status');
  el.textContent = text;
  el.classList.toggle('ready', isReady);
}

// -------------------------------------------------------------
// Engine Management: TFLite (WebAssembly) & WASM (Worker)
// -------------------------------------------------------------

async function initTFLiteEngine(useCDN = false) {
  if (typeof tflite !== 'undefined') {
    try {
      if (useCDN) {
        tflite.setWasmPath('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.9/dist/');
      } else {
        const vendorUrl = new URL('vendor/', window.location.href).href;
        tflite.setWasmPath(vendorUrl);
      }
      return true;
    } catch (e) {
      console.warn('setWasmPath warning:', e);
      return true;
    }
  }
  return false;
}

async function loadModel(modelKey) {
  currentModelKey = modelKey;
  const cfg = MODEL_CONFIGS[modelKey];
  engineReady = false;
  updateControls();
  setEngineStatus(`Đang nạp ${cfg.name}…`, false);
  $('model-info-pill').textContent = cfg.infoText;
  $('active-model-badge').textContent = cfg.badgeText;

  if (cfg.type === 'tflite') {
    // Check cache
    if (loadedTfliteModels[modelKey]) {
      engineReady = true;
      setEngineStatus(`Mô hình sẵn sàng: ${cfg.name} (${cfg.accuracyBadge})`, true);
      clearError();
      updateControls();
      return;
    }

    try {
      // 1. Try local vendor first
      await initTFLiteEngine(false);
      let model;
      try {
        model = await tflite.loadTFLiteModel(cfg.file);
      } catch (localErr) {
        console.warn('Local vendor wasm load failed, trying CDN fallback:', localErr);
        // 2. Fallback to CDN
        await initTFLiteEngine(true);
        model = await tflite.loadTFLiteModel(cfg.file);
      }

      loadedTfliteModels[modelKey] = model;
      engineReady = true;
      setEngineStatus(`Mô hình sẵn sàng: ${cfg.name} (${cfg.accuracyBadge})`, true);
      clearError();
    } catch (err) {
      console.error('Error loading TFLite model:', err);
      showError(`Không thể nạp mô hình ${cfg.name}: ${err.message}. Nhấp vào thanh trạng thái trên cùng để thử lại.`);
      setEngineStatus('Lỗi nạp mô hình (Nhấp để thử lại 🔄)', false);
    }
  } else if (cfg.type === 'wasm') {
    if (!wasmWorker) {
      initWasmWorker();
    } else if (wasmReady) {
      engineReady = true;
      setEngineStatus(`Mô hình sẵn sàng: ${cfg.name} (${cfg.accuracyBadge})`, true);
      clearError();
    }
  }
  updateControls();
}

function initWasmWorker() {
  wasmReady = false;
  if (wasmWorker) wasmWorker.terminate();
  wasmWorker = new Worker('inference-worker.js');

  const timeout = setTimeout(() => {
    if (!wasmReady && currentModelKey === 'baseline_wasm') {
      showError('Nạp mô hình WASM quá thời gian (30s). Hãy thử tải lại trang.');
      setEngineStatus('Không nạp được WASM', false);
    }
  }, 30000);

  wasmWorker.onmessage = ({ data }) => {
    if (data.type === 'ready') {
      clearTimeout(timeout);
      wasmReady = true;
      if (currentModelKey === 'baseline_wasm') {
        engineReady = true;
        setEngineStatus(`Mô hình sẵn sàng: WASM Baseline (${MODEL_CONFIGS.baseline_wasm.accuracyBadge})`, true);
        clearError();
        updateControls();
      }
      return;
    }

    if (data.id !== undefined && data.id !== requestId) return;
    clearTimeout(inferenceTimer);
    busy = false;

    if (data.type === 'error') {
      showError(data.error);
      updateControls();
      return;
    }

    if (data.type === 'result') {
      handleInferenceResult(data.scores, data.latency);
    }
  };

  wasmWorker.onerror = (e) => {
    clearTimeout(timeout);
    clearTimeout(inferenceTimer);
    busy = false;
    wasmReady = false;
    if (currentModelKey === 'baseline_wasm') {
      engineReady = false;
      showError('Lỗi khởi tạo WebAssembly Worker: ' + (e.message || 'Worker crash'));
      setEngineStatus('Lỗi WASM Engine', false);
      updateControls();
    }
  };
}

// Model dropdown listener
$('model-choice').addEventListener('change', (e) => {
  loadModel(e.target.value);
});

// -------------------------------------------------------------
// Advanced Medical Preprocessing Suite (CLAHE, Unsharp, Invert, Letterbox)
// -------------------------------------------------------------

const preprocessingConfig = {
  clahe: false,
  unsharp: false,
  invert: false,
  letterbox: false
};

function getPreprocessingSummary() {
  const parts = [];
  if (preprocessingConfig.clahe) parts.push('CLAHE Tương phản');
  if (preprocessingConfig.unsharp) parts.push('Làm nét viền');
  if (preprocessingConfig.invert) parts.push('Âm bản PACS');
  if (preprocessingConfig.letterbox) parts.push('Bảo toàn 1:1');
  return parts.length ? parts.join(' + ') : 'Mặc định (Khớp chuẩn huấn luyện)';
}

function updatePreprocessingStatusUI() {
  const statusEl = $('prep-status');
  if (statusEl) {
    statusEl.textContent = getPreprocessingSummary();
  }
}

function applyInvert(imageData) {
  const d = imageData.data;
  for (let i = 0; i < d.length; i += 4) {
    d[i] = 255 - d[i];
    d[i + 1] = 255 - d[i + 1];
    d[i + 2] = 255 - d[i + 2];
  }
  return imageData;
}

function applyUnsharpMask(imageData, strength = 0.65) {
  const src = imageData.data;
  const w = imageData.width;
  const h = imageData.height;
  const copy = new Uint8ClampedArray(src);

  for (let y = 1; y < h - 1; y++) {
    const rowOffset = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = (rowOffset + x) * 4;
      for (let c = 0; c < 3; c++) {
        const val = copy[idx + c];
        const top = copy[((y - 1) * w + x) * 4 + c];
        const bottom = copy[((y + 1) * w + x) * 4 + c];
        const left = copy[(rowOffset + (x - 1)) * 4 + c];
        const right = copy[(rowOffset + (x + 1)) * 4 + c];

        const laplacian = 4 * val - top - bottom - left - right;
        const enhanced = val + strength * laplacian;
        src[idx + c] = enhanced < 0 ? 0 : (enhanced > 255 ? 255 : enhanced);
      }
    }
  }
  return imageData;
}

function applyCLAHE(imageData, gridX = 8, gridY = 8, clipLimit = 2.5) {
  const src = imageData.data;
  const w = imageData.width;
  const h = imageData.height;
  const tileW = w / gridX;
  const tileH = h / gridY;
  const cdfs = [];

  // 1. Compute contextual tile CDFs
  for (let gy = 0; gy < gridY; gy++) {
    const row = [];
    for (let gx = 0; gx < gridX; gx++) {
      const x0 = Math.floor(gx * tileW);
      const x1 = Math.floor((gx + 1) * tileW);
      const y0 = Math.floor(gy * tileH);
      const y1 = Math.floor((gy + 1) * tileH);
      const tilePixels = (x1 - x0) * (y1 - y0);

      const hist = new Uint32Array(256);
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const idx = (y * w + x) * 4;
          const lum = Math.round(0.299 * src[idx] + 0.587 * src[idx + 1] + 0.114 * src[idx + 2]);
          hist[lum]++;
        }
      }

      // Clip limit redistribution
      const limit = Math.max(1, Math.round(clipLimit * (tilePixels / 256)));
      let excess = 0;
      for (let i = 0; i < 256; i++) {
        if (hist[i] > limit) {
          excess += hist[i] - limit;
          hist[i] = limit;
        }
      }
      const bonus = Math.floor(excess / 256);
      for (let i = 0; i < 256; i++) hist[i] += bonus;

      // Cumulative Distribution Function (CDF)
      const cdf = new Float32Array(256);
      let sum = 0;
      for (let i = 0; i < 256; i++) {
        sum += hist[i];
        cdf[i] = sum;
      }
      const maxVal = cdf[255] || 1;
      for (let i = 0; i < 256; i++) {
        cdf[i] = (cdf[i] / maxVal) * 255;
      }
      row.push(cdf);
    }
    cdfs.push(row);
  }

  // 2. Bilinear interpolation mapping
  for (let y = 0; y < h; y++) {
    const ty = (y - tileH / 2) / tileH;
    const y1 = Math.max(0, Math.min(gridY - 1, Math.floor(ty)));
    const y2 = Math.max(0, Math.min(gridY - 1, y1 + 1));
    const fy = Math.max(0, Math.min(1, ty - y1));

    for (let x = 0; x < w; x++) {
      const tx = (x - tileW / 2) / tileW;
      const x1 = Math.max(0, Math.min(gridX - 1, Math.floor(tx)));
      const x2 = Math.max(0, Math.min(gridX - 1, x1 + 1));
      const fx = Math.max(0, Math.min(1, tx - x1));

      const idx = (y * w + x) * 4;
      const r = src[idx], g = src[idx + 1], b = src[idx + 2];
      const lum = Math.round(0.299 * r + 0.587 * g + 0.114 * b);

      const v11 = cdfs[y1][x1][lum];
      const v12 = cdfs[y1][x2][lum];
      const v21 = cdfs[y2][x1][lum];
      const v22 = cdfs[y2][x2][lum];

      const newLum = (1 - fx) * (1 - fy) * v11 +
                     fx * (1 - fy) * v12 +
                     (1 - fx) * fy * v21 +
                     fx * fy * v22;

      const ratio = lum > 0 ? newLum / lum : 1;
      src[idx] = Math.min(255, Math.round(r * ratio));
      src[idx + 1] = Math.min(255, Math.round(g * ratio));
      src[idx + 2] = Math.min(255, Math.round(b * ratio));
    }
  }
  return imageData;
}

function renderPreprocessedCanvas(imgElement, targetWidth, targetHeight, options = preprocessingConfig) {
  const canvas = document.createElement('canvas');
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  const w = imgElement.naturalWidth || imgElement.width || targetWidth;
  const h = imgElement.naturalHeight || imgElement.height || targetHeight;

  let contentRect = { dx: 0, dy: 0, nw: targetWidth, nh: targetHeight };

  if (options.letterbox) {
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, targetWidth, targetHeight);
    const scale = Math.min(targetWidth / w, targetHeight / h);
    const nw = Math.max(1, Math.round(w * scale));
    const nh = Math.max(1, Math.round(h * scale));
    const dx = Math.round((targetWidth - nw) / 2);
    const dy = Math.round((targetHeight - nh) / 2);
    ctx.drawImage(imgElement, dx, dy, nw, nh);
    contentRect = { dx, dy, nw, nh };
  } else {
    ctx.drawImage(imgElement, 0, 0, targetWidth, targetHeight);
  }

  let imgData = ctx.getImageData(0, 0, targetWidth, targetHeight);

  if (options.clahe) {
    imgData = applyCLAHE(imgData, 8, 8, 2.5);
  }
  if (options.unsharp) {
    imgData = applyUnsharpMask(imgData, 0.65);
  }
  if (options.invert) {
    imgData = applyInvert(imgData);
  }

  ctx.putImageData(imgData, 0, 0);
  return { canvas, imgData, contentRect };
}

function updatePreprocessingDisplay() {
  updatePreprocessingStatusUI();
  if (!imageReady) return;

  const xray = $('xray');
  const procCanvas = $('processed-canvas');
  if (!xray || !procCanvas) return;

  const hasVisualFilters = preprocessingConfig.clahe || preprocessingConfig.unsharp || preprocessingConfig.invert;

  if (hasVisualFilters) {
    // Render preprocessed image at high resolution for display (max 1024px to keep UI responsive)
    const maxDim = 1024;
    const scale = Math.min(1, maxDim / Math.max(xray.naturalWidth, xray.naturalHeight));
    const dispW = Math.round(xray.naturalWidth * scale);
    const dispH = Math.round(xray.naturalHeight * scale);

    const { canvas } = renderPreprocessedCanvas(xray, dispW, dispH, {
      ...preprocessingConfig,
      letterbox: false // Natural aspect ratio for main image view
    });

    procCanvas.width = dispW;
    procCanvas.height = dispH;
    const pctx = procCanvas.getContext('2d');
    pctx.drawImage(canvas, 0, 0);

    procCanvas.hidden = false;
    xray.hidden = true;
  } else {
    procCanvas.hidden = true;
    xray.hidden = false;
  }
}

// Preprocessing Checkbox Listeners
['prep-clahe', 'prep-unsharp', 'prep-invert', 'prep-letterbox'].forEach(id => {
  const el = $(id);
  if (!el) return;
  el.addEventListener('change', (e) => {
    const key = id.replace('prep-', '');
    preprocessingConfig[key] = e.target.checked;
    updatePreprocessingDisplay();
  });
});

// -------------------------------------------------------------
// Image Input Handling & Out-of-Distribution (OOD) Validation
// -------------------------------------------------------------

function validateChestXrayInput(imgElement) {
  // Create small 96x96 canvas to compute fast statistical invariants
  const canvas = document.createElement('canvas');
  canvas.width = 96;
  canvas.height = 96;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(imgElement, 0, 0, 96, 96);
  const data = ctx.getImageData(0, 0, 96, 96).data;

  let totalSat = 0;
  let totalChDiff = 0;
  let lumSum = 0;
  const lums = [];

  const n = 96 * 96;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const sat = max === 0 ? 0 : (max - min) / max;
    const chDiff = (Math.abs(r - g) + Math.abs(g - b) + Math.abs(b - r)) / 3;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;

    totalSat += sat;
    totalChDiff += chDiff;
    lumSum += lum;
    lums.push(lum);
  }

  const avgSat = totalSat / n;
  const avgChDiff = totalChDiff / n;
  const avgLum = lumSum / n;

  let varSum = 0;
  for (let i = 0; i < n; i++) varSum += (lums[i] - avgLum) ** 2;
  const stdLum = Math.sqrt(varSum / n);

  const ratio = imgElement.naturalWidth / imgElement.naturalHeight;
  const isExtremeAspect = ratio < 0.45 || ratio > 2.2;

  // Criteria 1: Real CXR is monochromatic (grayscale or slight PACS blue tint)
  // Non-CXR photos (people, cats, nature, food) have high saturation
  if (avgSat > 0.14 || avgChDiff > 14) {
    return {
      valid: false,
      flag: 'color_detected',
      title: 'Phát hiện ảnh chụp thực tế có màu',
      message: `Ảnh có độ bão hòa màu cao (${(avgSat * 100).toFixed(1)}%) và độ lệch kênh màu RGB lớn. Ảnh chụp X-quang y tế chuẩn bắt buộc phải là ảnh đơn sắc thang độ xám (Grayscale).`,
      metrics: [`Độ bão hòa màu: ${(avgSat * 100).toFixed(1)}% (chuẩn < 12%)`, `Lệch kênh RGB: ${avgChDiff.toFixed(1)}`]
    };
  }

  // Criteria 2: Real CXR has dark air and white ribs/heart
  if (stdLum < 20) {
    return {
      valid: false,
      flag: 'low_contrast',
      title: 'Độ tương phản quang học không đạt chuẩn',
      message: `Ảnh thiếu dải tương phản cản quang (Độ lệch chuẩn mức xám = ${stdLum.toFixed(1)}). Không phát hiện cấu trúc lồng ngực và phế trường.`,
      metrics: [`Độ lệch chuẩn mức xám: ${stdLum.toFixed(1)} (chuẩn > 25)`]
    };
  }

  // Criteria 3: Aspect ratio
  if (isExtremeAspect) {
    return {
      valid: false,
      flag: 'extreme_aspect',
      title: 'Tỷ lệ khung hình bất thường',
      message: `Tỷ lệ rộng/cao (${ratio.toFixed(2)}) không phù hợp với phim chụp lồng ngực tiêu chuẩn (thường xấp xỉ 1:1 hoặc 4:3).`,
      metrics: [`Tỷ lệ rộng/cao: ${ratio.toFixed(2)} (chuẩn 0.5 - 2.0)`]
    };
  }

  return {
    valid: true,
    metrics: { avgSat, avgChDiff, stdLum }
  };
}

function resetResult({ preserveValidation = false } = {}) {
  currentResult = null;
  $('result').hidden = true;
  $('result-empty').hidden = preserveValidation && !imageValidationResult.valid ? true : false;
  $('ood-result-disclaimer').hidden = true;
  if ($('clinical-cds-box')) $('clinical-cds-box').hidden = true;
  if (!preserveValidation) {
    $('ood-warning').hidden = true;
    forceAnalyzeOOD = false;
    imageValidationResult = { valid: true };
  }
  hideHeatmap();
  clearError();
  updateControls();
}

async function loadImage(src, name, revoke = false) {
  if (busy) return;
  const version = ++imageVersion;
  imageReady = false;
  resetResult();

  const image = new Image();
  try {
    image.src = src;
    await image.decode();
    if (version !== imageVersion) return;
    if (image.naturalWidth * image.naturalHeight > 40000000) {
      throw new Error('Ảnh quá lớn (> 40 Megapixels). Hãy chọn ảnh có độ phân giải nhỏ hơn.');
    }
    $('xray').src = src;
    await $('xray').decode();
    imageName = name;
    imageReady = true;
    $('image-meta').textContent = `${image.naturalWidth} × ${image.naturalHeight} px · ${name}`;
    $('xray').hidden = false;
    $('empty-image').hidden = true;
    updatePreprocessingDisplay();

    // Run Out-of-Distribution (OOD) Validation
    imageValidationResult = validateChestXrayInput($('xray'));
    if ($('quick-replace')) $('quick-replace').hidden = false;

    if (imageValidationResult.valid) {
      $('image-label').textContent = '✓ X-QUANG HỢP LỆ';
      $('image-label').className = 'image-corner valid-cxr';
      $('image-label').hidden = false;
      $('ood-warning').hidden = true;
      $('result-empty').hidden = false;
    } else {
      $('image-label').textContent = '⚠️ KHÔNG PHẢI X-QUANG NGỰC';
      $('image-label').className = 'image-corner invalid-cxr';
      $('image-label').hidden = false;

      // Show OOD warning box
      $('ood-message').textContent = imageValidationResult.message;
      const metricsRow = $('ood-metrics-row');
      metricsRow.replaceChildren();
      (imageValidationResult.metrics || []).forEach(mText => {
        const span = document.createElement('span');
        span.className = 'ood-metric-tag';
        span.textContent = mText;
        metricsRow.append(span);
      });

      $('result-empty').hidden = true;
      $('ood-warning').hidden = false;
    }

    clearError();
  } catch (e) {
    if (version === imageVersion) {
      $('xray').hidden = true;
      $('empty-image').hidden = false;
      $('image-label').hidden = true;
      if ($('quick-replace')) $('quick-replace').hidden = true;
      $('image-meta').textContent = 'Ảnh không hợp lệ';
      showError(e.message === 'The source image cannot be decoded.' ? 'Không thể đọc ảnh. Vui lòng chọn tệp JPG, PNG hoặc WEBP hợp lệ.' : e.message);
    }
  } finally {
    if (revoke) URL.revokeObjectURL(src);
    updateControls();
  }
}

// OOD Button event listeners
$('ood-choose-other').addEventListener('click', () => $('file-input').click());
$('ood-force-analyze').addEventListener('click', () => {
  forceAnalyzeOOD = true;
  $('ood-warning').hidden = true;
  updateControls();
  $('analyze').click();
});

function handleFileUpload(file) {
  if (!file || busy) return;
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
    showError('Định dạng tệp không được hỗ trợ. Chỉ nhận JPG, PNG hoặc WEBP.');
    return;
  }
  if (file.size > 15 * 1024 * 1024) {
    showError('Kích thước ảnh vượt quá giới hạn 15 MB.');
    return;
  }
  showView('studio');
  loadImage(URL.createObjectURL(file), file.name, true);
}

['choose-file', 'replace', 'quick-replace'].forEach(id => {
  const el = $(id);
  if (el) el.addEventListener('click', () => $('file-input').click());
});
$('file-input').addEventListener('change', e => {
  handleFileUpload(e.target.files[0]);
  e.target.value = '';
});

const dropzone = $('dropzone');
['dragenter', 'dragover'].forEach(type => dropzone.addEventListener(type, e => {
  e.preventDefault();
  dropzone.classList.add('dragging');
}));
['dragleave', 'drop'].forEach(type => dropzone.addEventListener(type, e => {
  e.preventDefault();
  dropzone.classList.remove('dragging');
}));
dropzone.addEventListener('drop', e => handleFileUpload(e.dataTransfer.files[0]));

document.querySelectorAll('.sample').forEach(el => el.addEventListener('click', () => {
  loadImage('samples/' + el.dataset.sample, el.dataset.sample);
}));

// -------------------------------------------------------------
// Inference Execution (Supports Float32, INT8 uint8/int32 & WASM)
// -------------------------------------------------------------

function escapeHTML(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function getExpectedInputDType(model) {
  const declared = model && model.inputs && model.inputs[0] && model.inputs[0].dtype;
  return declared === 'int32' ? 'int32' : 'float32';
}

function createModelInputTensor(rgbFloatBuffer, model) {
  const dtype = getExpectedInputDType(model);
  if (dtype === 'int32') {
    const intBuffer = new Int32Array(rgbFloatBuffer.length);
    for (let i = 0; i < rgbFloatBuffer.length; i++) {
      const v = Math.round(rgbFloatBuffer[i]);
      intBuffer[i] = v < 0 ? 0 : (v > 255 ? 255 : v);
    }
    return tf.tensor(intBuffer, [1, 96, 96, 3], 'int32');
  }
  return tf.tensor(rgbFloatBuffer, [1, 96, 96, 3], 'float32');
}

function extractNormalizedScores(scoresArray) {
  // Output order: 0: bacteria, 1: normal, 2: virus
  // Strict output validation for both Float32 [0..1] and INT8/UINT8 quantized outputs [0..255]
  if (!scoresArray || scoresArray.length < 3) {
    throw new Error('Đầu ra mô hình không hợp lệ (thiếu số lớp dự đoán).');
  }
  const raw = [Number(scoresArray[0]), Number(scoresArray[1]), Number(scoresArray[2])];
  if (!raw.every(v => Number.isFinite(v) && v >= 0)) {
    throw new Error('Đầu ra mô hình không hợp lệ (chứa giá trị NaN hoặc âm).');
  }
  const sum = raw[0] + raw[1] + raw[2];
  if (!Number.isFinite(sum) || sum <= 0) {
    throw new Error('Đầu ra mô hình không hợp lệ (tổng xác suất bằng 0).');
  }
  return {
    bacteria: raw[0] / sum,
    normal: raw[1] / sum,
    virus: raw[2] / sum
  };
}

async function runTFLiteInference(imgElement, model) {
  const start = performance.now();

  // Extract model input using the active Preprocessing Suite (default: direct 96x96 RGB matching training)
  const { imgData, contentRect } = renderPreprocessedCanvas(imgElement, 96, 96, preprocessingConfig);
  const data = imgData.data;

  // Flatten to Float32Array [1, 96, 96, 3] with values in [0..255]
  const inputBuffer = new Float32Array(1 * 96 * 96 * 3);
  let ptr = 0;
  for (let i = 0; i < data.length; i += 4) {
    inputBuffer[ptr++] = data[i];     // Red
    inputBuffer[ptr++] = data[i + 1]; // Green
    inputBuffer[ptr++] = data[i + 2]; // Blue
  }

  // Create tfjs tensor matching model's expected dtype ('float32' or 'int32' for uint8 INT8 models)
  const inputTensor = createModelInputTensor(inputBuffer, model);
  let outputTensor = null;

  try {
    outputTensor = model.predict(inputTensor);
    const scoresArray = await outputTensor.data();
    const latency = performance.now() - start;
    const scores = extractNormalizedScores(scoresArray);
    return { scores, latency, inputBuffer, contentRect };
  } finally {
    inputTensor.dispose();
    if (outputTensor && typeof outputTensor.dispose === 'function') {
      outputTensor.dispose();
    }
  }
}

function runWasmInference(imgElement) {
  // Edge Impulse WASM expects 160x120 grayscale float array [0..255] with active preprocessing
  const { imgData } = renderPreprocessedCanvas(imgElement, 160, 120, preprocessingConfig);
  const rgba = imgData.data;
  const pixels = new Float32Array(19200);

  for (let i = 0; i < pixels.length; i++) {
    pixels[i] = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
  }

  wasmWorker.postMessage({ pixels, id: ++requestId }, [pixels.buffer]);
  inferenceTimer = setTimeout(() => {
    if (wasmWorker) wasmWorker.terminate();
    busy = false;
    wasmReady = false;
    engineReady = false;
    showError('Quá thời gian suy luận (30s). Bộ suy luận WASM đang khởi động lại.');
    initWasmWorker();
    updateControls();
  }, 30000);
}

$('analyze').addEventListener('click', async () => {
  if (!engineReady || !imageReady || busy) return;
  resetResult({ preserveValidation: true });
  busy = true;
  updateControls();

  const cfg = MODEL_CONFIGS[currentModelKey];

  try {
    if (cfg.type === 'tflite') {
      const model = loadedTfliteModels[currentModelKey];
      if (!model) throw new Error('Mô hình chưa được nạp vào bộ nhớ.');
      const { scores, latency, inputBuffer, contentRect } = await runTFLiteInference($('xray'), model);
      busy = false;
      handleInferenceResult(scores, latency);

      // Generate inflammation heatmap if pneumonia (Bacteria or Virus)
      const topKey = Object.keys(scores).reduce((a, b) => scores[a] >= scores[b] ? a : b);
      if (topKey !== 'normal') {
        generateInflammationHeatmap($('xray'), model, topKey, scores, inputBuffer, contentRect);
      } else {
        hideHeatmap();
      }
    } else if (cfg.type === 'wasm') {
      runWasmInference($('xray'));
    }
  } catch (err) {
    busy = false;
    console.error('Inference error:', err);
    showError('Không thể phân tích ảnh: ' + err.message);
    updateControls();
  }
});

// -------------------------------------------------------------
// Saliency / Heatmap Localization of Pneumonia Lesions
// -------------------------------------------------------------

function turboColormap(val) {
  // Returns [R, G, B, Alpha] for medical heatmap
  // Low (< 0.2): completely transparent (keeps normal lung tissue clear)
  if (val <= 0.22) return [0, 0, 0, 0];

  const norm = (val - 0.22) / 0.78; // map [0.22..1.0] to [0..1]
  if (norm < 0.25) {
    const t = norm / 0.25;
    return [0, Math.round(180 * t), 255, Math.round(130 * t + 40)];
  } else if (norm < 0.5) {
    const t = (norm - 0.25) / 0.25;
    return [0, 255, Math.round(255 * (1 - t)), Math.round(180)];
  } else if (norm < 0.75) {
    const t = (norm - 0.5) / 0.25;
    return [Math.round(255 * t), 255, 0, Math.round(210)];
  } else {
    const t = (norm - 0.75) / 0.25;
    return [255, Math.round(255 * (1 - t) * 0.4), 0, Math.round(240)];
  }
}

// Run id: bumped whenever the heatmap is hidden/reset so a slow run for an old image never draws.
let heatmapRunId = 0;

// Soft anatomical prior: two blurred ellipses over the lung fields (relative to the image content).
function lungPrior(relX, relY) {
  let p = 0;
  for (const cx of [0.30, 0.70]) {
    const d = Math.hypot((relX - cx) / 0.18, (relY - 0.47) / 0.36);
    p = Math.max(p, Math.min(1, Math.max(0, (1.05 - d) / 0.30)));
  }
  return p;
}

// Separable box blur on an interleaved 96x96xC float buffer (edge-clamped).
function boxBlur96(src, channels, radius) {
  const N = 96, tmp = new Float32Array(src.length), out = new Float32Array(src.length);
  const pass = (from, to, horizontal) => {
    for (let a = 0; a < N; a++) {
      for (let b = 0; b < N; b++) {
        for (let c = 0; c < channels; c++) {
          let s = 0;
          for (let k = -radius; k <= radius; k++) {
            const q = Math.min(N - 1, Math.max(0, b + k));
            const idx = horizontal ? (a * N + q) : (q * N + a);
            s += from[idx * channels + c];
          }
          const o = horizontal ? (a * N + b) : (b * N + a);
          to[o * channels + c] = s / (2 * radius + 1);
        }
      }
    }
  };
  pass(src, tmp, true);
  pass(tmp, out, false);
  return out;
}

// Gaussian blur on a single-channel 96x96 map.
function gaussBlur96(src, sigma) {
  const r = Math.ceil(sigma * 3), kernel = [];
  let ksum = 0;
  for (let k = -r; k <= r; k++) { const v = Math.exp(-(k * k) / (2 * sigma * sigma)); kernel.push(v); ksum += v; }
  const N = 96, tmp = new Float32Array(N * N), out = new Float32Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    let s = 0;
    for (let k = -r; k <= r; k++) s += kernel[k + r] * src[y * N + Math.min(N - 1, Math.max(0, x + k))];
    tmp[y * N + x] = s / ksum;
  }
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    let s = 0;
    for (let k = -r; k <= r; k++) s += kernel[k + r] * tmp[Math.min(N - 1, Math.max(0, y + k)) * N + x];
    out[y * N + x] = s / ksum;
  }
  return out;
}

/*
 * Occlusion sensitivity map.
 * A 20px window (on the 96x96 model input) slides with stride 6 over the lung fields; each window is
 * replaced by a blurred copy of itself and the model is re-run. The pneumonia evidence lost
 * (P(bacteria)+P(virus) before minus after) is averaged over all windows covering each pixel.
 * The map therefore shows where THE MODEL found its evidence — not image brightness.
 */
async function generateInflammationHeatmap(imgElement, model, targetClass, scores, originalInputBuffer, contentRect = { dx: 0, dy: 0, nw: 96, nh: 96 }) {
  const runId = ++heatmapRunId;
  const canvas = $('heatmap-canvas');
  const badge = $('heatmap-badge');

  const dx = Math.max(0, Math.min(95, contentRect.dx || 0));
  const dy = Math.max(0, Math.min(95, contentRect.dy || 0));
  const nw = Math.max(1, Math.min(96 - dx, contentRect.nw || 96));
  const nh = Math.max(1, Math.min(96 - dy, contentRect.nh || 96));

  const N = 96;
  const PATCH = Math.max(8, Math.min(20, nw, nh));
  const STRIDE = 6;

  // Prior over the 96x96 grid, relative to the image content (handles letterbox)
  const prior = new Float32Array(N * N);
  for (let y = dy; y < dy + nh; y++) {
    for (let x = dx; x < dx + nw; x++) {
      prior[y * N + x] = lungPrior((x - dx + 0.5) / nw, (y - dy + 0.5) / nh);
    }
  }

  const blurred = boxBlur96(originalInputBuffer, 3, 12);
  const positions = (start, len) => {
    const p = [];
    for (let v = start; v < start + len - PATCH; v += STRIDE) p.push(v);
    p.push(start + len - PATCH);
    return p;
  };
  const windows = [];
  for (const y0 of positions(dy, nh)) {
    for (const x0 of positions(dx, nw)) {
      const c = (y0 + (PATCH >> 1)) * N + (x0 + (PATCH >> 1));
      if (prior[c] >= 0.05) windows.push([x0, y0]);
    }
  }

  badge.textContent = 'ĐANG TÍNH BẢN ĐỒ NHIỆT… 0%';
  badge.hidden = false;

  const baseNormal = scores.normal;
  const acc = new Float32Array(N * N);
  const cnt = new Float32Array(N * N);
  const masked = new Float32Array(originalInputBuffer.length);

  for (let i = 0; i < windows.length; i++) {
    const [x0, y0] = windows[i];
    masked.set(originalInputBuffer);
    for (let y = y0; y < y0 + PATCH; y++) {
      for (let x = x0; x < x0 + PATCH; x++) {
        const p = (y * N + x) * 3;
        masked[p] = blurred[p];
        masked[p + 1] = blurred[p + 1];
        masked[p + 2] = blurred[p + 2];
      }
    }

    let drop = 0;
    const tensor = createModelInputTensor(masked, model);
    let out = null;
    try {
      out = model.predict(tensor);
      const res = extractNormalizedScores(await out.data());
      drop = res.normal - baseNormal; // evidence for pneumonia removed by hiding this window
    } catch (e) {
      drop = 0;
    } finally {
      tensor.dispose();
      if (out && typeof out.dispose === 'function') out.dispose();
    }
    if (runId !== heatmapRunId) return; // image changed / result reset meanwhile

    for (let y = y0; y < y0 + PATCH; y++) {
      for (let x = x0; x < x0 + PATCH; x++) {
        acc[y * N + x] += drop;
        cnt[y * N + x] += 1;
      }
    }
    if (i % 8 === 0) badge.textContent = `ĐANG TÍNH BẢN ĐỒ NHIỆT… ${Math.round((i / windows.length) * 100)}%`;
  }

  let heat = new Float32Array(N * N);
  for (let i = 0; i < heat.length; i++) heat[i] = cnt[i] > 0 ? Math.max(0, acc[i] / cnt[i]) : 0;
  heat = gaussBlur96(heat, 2.5);

  let maxVal = 0;
  for (let i = 0; i < heat.length; i++) {
    heat[i] *= prior[i];
    if (heat[i] > maxVal) maxVal = heat[i];
  }
  // Absolute floor: a 1–2% probability change is not stretched into a bright red hotspot.
  const scale = Math.max(maxVal, 0.05);
  const focused = maxVal >= 0.02;

  // Render colored RGBA at 96x96
  const workCanvas = document.createElement('canvas');
  workCanvas.width = N;
  workCanvas.height = N;
  const wctx = workCanvas.getContext('2d');
  const heatBuffer = wctx.createImageData(N, N);
  for (let i = 0; i < heat.length; i++) {
    const [r, g, b, a] = turboColormap(heat[i] / scale);
    const p = i * 4;
    heatBuffer.data[p] = r;
    heatBuffer.data[p + 1] = g;
    heatBuffer.data[p + 2] = b;
    heatBuffer.data[p + 3] = a;
  }
  wctx.putImageData(heatBuffer, 0, 0);

  // Map the content rect of the model input back onto the full-resolution image
  const w = imgElement.naturalWidth;
  const h = imgElement.naturalHeight;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.filter = `blur(${Math.max(2, Math.round(Math.max(w, h) / 80))}px)`;
  ctx.drawImage(workCanvas, dx, dy, nw, nh, 0, 0, w, h);
  ctx.filter = 'none';

  canvas.hidden = false;
  canvas.style.opacity = $('heatmap-opacity').value / 100;

  badge.textContent = !focused
    ? 'MÔ HÌNH KHÔNG KHU TRÚ VÙNG RÕ RỆT'
    : (targetClass === 'bacteria'
      ? 'VÙNG MÔ HÌNH DỰA VÀO · VI KHUẨN (OCCLUSION MAP)'
      : 'VÙNG MÔ HÌNH DỰA VÀO · VIRUS (OCCLUSION MAP)');
  badge.hidden = false;
  $('heatmap-controls-bar').hidden = false;
  $('toggle-heatmap').checked = true;

  const statusEl = $('legend-status');
  if (statusEl) {
    statusEl.className = targetClass === 'bacteria' ? 'legend-status active-bacteria' : 'legend-status active-virus';
    statusEl.textContent = !focused
      ? 'Bằng chứng phân bố rải rác — không có vùng nào ảnh hưởng mạnh tới kết quả'
      : (targetClass === 'bacteria'
        ? 'Vùng đông đặc phế nang (Bacteria)'
        : 'Thâm nhiễm mô kẽ lan tỏa (Virus)');
  }
  updateControls();
}

function hideHeatmap() {
  heatmapRunId++;
  $('heatmap-canvas').hidden = true;
  $('heatmap-badge').hidden = true;
  $('heatmap-controls-bar').hidden = true;
  const statusEl = $('legend-status');
  if (statusEl) {
    if (currentResult && currentResult.top === 'normal') {
      statusEl.className = 'legend-status active-normal';
      statusEl.textContent = 'Nhu mô thông khí bình thường (Không có tổn thương)';
    } else {
      statusEl.className = 'legend-status';
      statusEl.textContent = 'Chờ phân tích ảnh';
    }
  }
  updateControls();
}

// Heatmap toggle and opacity listeners
$('toggle-heatmap').addEventListener('change', (e) => {
  $('heatmap-canvas').hidden = !e.target.checked;
  $('heatmap-badge').hidden = !e.target.checked;
});

$('toggle-heatmap-btn').addEventListener('click', () => {
  $('toggle-heatmap').checked = !$('toggle-heatmap').checked;
  $('toggle-heatmap').dispatchEvent(new Event('change'));
});

$('heatmap-opacity').addEventListener('input', (e) => {
  const val = e.target.value;
  $('heatmap-canvas').style.opacity = val / 100;
  $('opacity-label').textContent = val + '%';
});

// -------------------------------------------------------------
// Clinical Context Intake & Clinical Decision Support (CDS)
// -------------------------------------------------------------

const AGE_LABELS = {
  unknown: 'Chưa cung cấp',
  child_under5: 'Trẻ nhỏ (< 5 tuổi)',
  child_5_15: 'Trẻ em (5 – 15 tuổi)',
  adult: 'Người lớn (16 – 64 tuổi)',
  elderly: 'Người cao tuổi (≥ 65 tuổi)'
};

const SPUTUM_LABELS = {
  unknown: 'Chưa cung cấp',
  none: 'Không ho',
  dry: 'Ho khan',
  clear: 'Đờm trắng / trong',
  purulent: 'Đờm vàng / xanh mủ',
  bloody: 'Đờm lẫn máu / gỉ sắt'
};

function getClinicalContext() {
  const ageGroup = $('clin-age') ? $('clin-age').value : 'unknown';
  const sputum = $('clin-sputum') ? $('clin-sputum').value : 'unknown';
  const prolongedFever = $('clin-fever') ? $('clin-fever').checked : false;
  const chestRetractions = $('clin-retractions') ? $('clin-retractions').checked : false;
  const chestPain = $('clin-chest-pain') ? $('clin-chest-pain').checked : false;
  const hasInput = ageGroup !== 'unknown' || sputum !== 'unknown' || prolongedFever || chestRetractions || chestPain;

  return {
    hasInput,
    ageGroup,
    ageLabel: AGE_LABELS[ageGroup] || AGE_LABELS.unknown,
    sputum,
    sputumLabel: SPUTUM_LABELS[sputum] || SPUTUM_LABELS.unknown,
    prolongedFever,
    chestRetractions,
    chestPain
  };
}

function formatClinicalSummary(clin) {
  if (!clin || !clin.hasInput) return 'Chưa nhập thông tin lâm sàng';
  const parts = [];
  if (clin.ageGroup !== 'unknown') parts.push(`Tuổi: ${clin.ageLabel}`);
  if (clin.sputum !== 'unknown') parts.push(`Ho/Đờm: ${clin.sputumLabel}`);
  if (clin.prolongedFever) parts.push('Sốt cao/kéo dài');
  if (clin.chestRetractions) parts.push('Thở rút lõm lồng ngực');
  if (clin.chestPain) parts.push('Đau ngực/Mệt lả');
  return parts.join(' · ');
}

function buildClinicalRecommendations(top, scores, clinical) {
  const topScore = scores[top] || 0;
  const confidenceLevel = topScore >= 0.75 ? 'high' : (topScore >= 0.50 ? 'medium' : 'low');
  const isRedFlag = clinical.chestRetractions || clinical.sputum === 'bloody';
  const isAdultOrElderly = clinical.ageGroup === 'adult' || clinical.ageGroup === 'elderly';
  const hasBacterialClues = clinical.sputum === 'purulent' || clinical.prolongedFever;
  const hasViralClues = clinical.sputum === 'dry' || clinical.sputum === 'clear';
  const hasStrongSymptoms = clinical.prolongedFever || clinical.sputum === 'purulent' || clinical.chestPain || isRedFlag;

  let level = 'routine'; // 'urgent' | 'caution' | 'routine'
  let badge = 'THEO DÕI CHUẨN';
  let alertBanner = '';
  let summary = '';
  const steps = [];

  if (isRedFlag) {
    level = 'urgent';
    badge = 'ƯU TIÊN ĐÁNH GIÁ CẤP CỨU';
    alertBanner = 'CẢNH BÁO DẤU HIỆU NẶNG: Ghi nhận thở rút lõm lồng ngực / khó thở hoặc ho đờm lẫn máu. Cần thăm khám cấp cứu, đo SpO2 và đánh giá suy hô hấp ngay lập tức — không chờ đợi kết quả AI.';
    steps.push('Đo độ bão hòa oxy máu (SpO2), đếm nhịp thở, mạch, huyết áp và khám cấp cứu hô hấp ngay.');
  }

  if (top === 'bacteria') {
    if (level !== 'urgent') {
      level = confidenceLevel === 'high' ? 'caution' : 'caution';
      badge = confidenceLevel === 'high' ? 'NGHI VI KHUẨN · CẦN XÁC NHẬN' : 'ĐỘ TIN CẬY CHƯA CAO · CẦN ĐỐI CHIẾU';
    }
    summary = confidenceLevel === 'high'
      ? 'Hình ảnh X-quang có xu hướng hướng tới đông đặc nhu mô nghi do vi khuẩn.'
      : 'AI nghiêng về nhóm vi khuẩn nhưng độ tin cậy ở mức trung bình/thấp — cần thận trọng vì X-quang phẳng dễ chồng lấp giữa vi khuẩn và virus.';
    if (hasBacterialClues) {
      summary += ' Thông tin lâm sàng (sốt kéo dài / đờm vàng-xanh mủ) có tính tương đồng với hướng nhiễm khuẩn.';
    } else if (hasViralClues) {
      summary += ' Lưu ý: Biểu hiện ho khan/đờm trong không thật điển hình cho vi khuẩn — cần xét nghiệm bổ sung để tránh lạm dụng kháng sinh.';
    }
    steps.push('Nghe phổi lâm sàng đánh giá ran nổ, ran ẩm khu trú hoặc hội chứng đông đặc phổi.');
    steps.push('Xét nghiệm công thức máu (bạch cầu WBC, tỷ lệ bạch cầu trung tính) và chỉ điểm viêm CRP / Procalcitonin để phân biệt nhiễm khuẩn và virus.');
    steps.push('Cân nhắc nhuộm soi và cấy đờm (kèm kháng sinh đồ) nếu có đờm mủ vàng-xanh, bệnh nặng hoặc không đáp ứng điều trị ban đầu.');
  } else if (top === 'virus') {
    if (level !== 'urgent') {
      level = 'caution';
      badge = confidenceLevel === 'high' ? 'NGHI VIRUS · THEO DÕI BỘI NHIỄM' : 'ĐỘ TIN CẬY CHƯA CAO · CẦN ĐỐI CHIẾU';
    }
    summary = confidenceLevel === 'high'
      ? 'Hình ảnh X-quang gợi ý kiểu thâm nhiễm mô kẽ lan tỏa hướng tới nguyên nhân virus.'
      : 'AI gợi ý nhóm virus với độ tin cậy trung bình/thấp (trên tập kiểm chuẩn, lớp Virus có F1 = 66.37% do dễ nhầm với giai đoạn sớm của vi khuẩn).';
    if (hasBacterialClues) {
      summary += ' Cảnh báo: Bệnh nhân có sốt kéo dài hoặc đờm vàng-xanh mủ — cần tầm soát nguy cơ bội nhiễm vi khuẩn đi kèm.';
    }
    steps.push('Nghe phổi, theo dõi sát nhịp thở và SpO2; đánh giá mức độ gắng sức hô hấp.');
    steps.push('Xét nghiệm công thức máu (WBC) và CRP để hỗ trợ loại trừ bội nhiễm vi khuẩn trước khi quyết định có dùng kháng sinh hay không.');
    steps.push('Cân nhắc test nhanh hoặc PCR tác nhân virus hô hấp (Cúm A/B, RSV, SARS-CoV-2) tùy yếu tố dịch tễ.');
  } else {
    // normal
    if (hasStrongSymptoms) {
      if (level !== 'urgent') {
        level = 'caution';
        badge = 'LỆCH LÂM SÀNG · CẢNH BÁO ÂM TÍNH GIẢ';
      }
      summary = 'AI đánh giá phim X-quang hướng về Bình thường, nhưng người bệnh đang có triệu chứng lâm sàng rõ rệt. Viêm phổi giai đoạn sớm hoặc viêm tiểu phế quản có thể chưa tạo đám mờ rõ trên phim X-quang thẳng.';
      steps.push('Nghe phổi kỹ hai bên phế trường; không loại trừ viêm phổi chỉ dựa trên một phim X-quang bình thường khi triệu chứng rầm rộ.');
      steps.push('Xét nghiệm công thức máu (WBC) và CRP nếu sốt kéo dài > 3 ngày hoặc ho đờm vàng-xanh mủ.');
      steps.push('Theo dõi sát diễn tiến trong 24–48 giờ và chụp lại X-quang nếu triệu chứng nặng lên.');
    } else {
      if (level !== 'urgent') {
        level = confidenceLevel === 'high' ? 'routine' : 'caution';
        badge = confidenceLevel === 'high' ? 'NHU MÔ THÔNG KHÍ TỐT' : 'CẦN BÁC SĨ ĐỌC XÁC NHẬN';
      }
      summary = confidenceLevel === 'high'
        ? 'Phim X-quang cho thấy nhu mô phổi thông khí đều với độ tin cậy cao và chưa ghi nhận dấu hiệu cảnh báo lâm sàng.'
        : 'AI nghiêng về Bình thường nhưng độ tin cậy chưa cao — vẫn cần bác sĩ chuyên khoa đối chiếu trực tiếp trên phim gốc.';
      steps.push('Kết hợp nghe phổi và khai thác đầy đủ tiền sử bệnh lý hô hấp của người bệnh.');
      steps.push('Hướng dẫn người bệnh tái khám ngay nếu xuất hiện sốt cao kéo dài, khó thở tăng dần hoặc đau tức ngực.');
    }
  }

  // Domain shift & low/medium confidence imaging escalation
  if (isAdultOrElderly) {
    steps.push('Lưu ý lệch miền tuổi (Domain Shift): Mô hình huấn luyện chủ yếu trên dữ liệu X-quang nhi khoa; với người lớn/cao tuổi (xương sườn dày, dễ có bệnh nền), cần bác sĩ Chẩn đoán hình ảnh đọc đối chiếu độc lập.');
  }
  if (confidenceLevel !== 'high' || clinical.ageGroup === 'elderly' || clinical.sputum === 'bloody') {
    steps.push('Khi độ tin cậy AI trung bình/thấp, tổn thương không điển hình hoặc nghi biến chứng (tràn dịch, áp-xe, u phổi ở người cao tuổi): cân nhắc chụp X-quang tư thế nghiêng, siêu âm phổi hoặc chụp CT lồng ngực liều thấp (ưu tiên hơn MRI cho nhu mô phổi).');
  }

  return { level, badge, alertBanner, summary, steps, confidenceLevel };
}

function renderClinicalCDS() {
  const box = $('clinical-cds-box');
  if (!box || !currentResult) return;

  const clinical = getClinicalContext();
  const cds = buildClinicalRecommendations(currentResult.top, currentResult.scores, clinical);
  currentResult.clinical = clinical;
  currentResult.cds = cds;

  box.hidden = false;
  box.className = 'cds-box' + (cds.level === 'urgent' ? ' cds-urgent' : (cds.level === 'caution' ? ' cds-caution' : ''));

  const badgeEl = $('cds-level-badge');
  badgeEl.textContent = cds.badge;
  badgeEl.className = 'cds-level-badge' + (cds.level === 'urgent' ? ' level-urgent' : (cds.level === 'caution' ? ' level-caution' : ''));

  const alertEl = $('cds-alert-banner');
  if (cds.alertBanner) {
    alertEl.textContent = cds.alertBanner;
    alertEl.hidden = false;
  } else {
    alertEl.hidden = true;
    alertEl.textContent = '';
  }

  $('cds-summary').textContent = cds.summary;

  const list = $('cds-steps-list');
  list.replaceChildren();
  cds.steps.forEach(stepText => {
    const li = document.createElement('li');
    li.textContent = stepText;
    list.appendChild(li);
  });
}

// Recompute CDS recommendations live when user adjusts clinical inputs after inference
['clin-age', 'clin-sputum', 'clin-fever', 'clin-retractions', 'clin-chest-pain'].forEach(id => {
  const el = $(id);
  if (el) {
    el.addEventListener('change', () => {
      if (currentResult) renderClinicalCDS();
    });
  }
});

if ($('reset-clinical')) {
  $('reset-clinical').addEventListener('click', () => {
    if ($('clin-age')) $('clin-age').value = 'unknown';
    if ($('clin-sputum')) $('clin-sputum').value = 'unknown';
    if ($('clin-fever')) $('clin-fever').checked = false;
    if ($('clin-retractions')) $('clin-retractions').checked = false;
    if ($('clin-chest-pain')) $('clin-chest-pain').checked = false;
    if (currentResult) renderClinicalCDS();
  });
}

// -------------------------------------------------------------
// Result Presentation & Session History
// -------------------------------------------------------------

function updateHistoryIndicators() {
  $('history-count').textContent = sessionHistory.length;
  if ($('clear-history')) $('clear-history').disabled = !sessionHistory.length;
  if ($('quick-clear-history')) $('quick-clear-history').hidden = sessionHistory.length === 0;
}

function clearAllHistory() {
  sessionHistory = [];
  updateHistoryIndicators();
  renderHistory();
}

function handleInferenceResult(scores, latency) {
  const cfg = MODEL_CONFIGS[currentModelKey];
  const top = Object.keys(scores).reduce((a, b) => scores[a] >= scores[b] ? a : b);
  const clinical = getClinicalContext();
  const cds = buildClinicalRecommendations(top, scores, clinical);

  currentResult = {
    filename: imageName,
    createdAt: new Date().toISOString(),
    modelKey: currentModelKey,
    modelName: cfg.name,
    modelAccuracy: cfg.accuracyBadge,
    order: [...cfg.order],
    prepInfo: getPreprocessingSummary(),
    scores,
    top,
    topScore: scores[top],
    latencyMs: latency,
    clinical,
    cds,
    purpose: 'Nghiên cứu khoa học kỹ thuật; không dùng để chẩn đoán lâm sàng'
  };

  sessionHistory.unshift({ ...currentResult });
  sessionHistory = sessionHistory.slice(0, 30);
  updateHistoryIndicators();

  renderResult();
  updateControls();
}

function renderResult() {
  if (!currentResult) return;
  $('result-empty').hidden = true;
  $('result').hidden = false;

  const oodDisclaimer = $('ood-result-disclaimer');
  if (oodDisclaimer) {
    oodDisclaimer.hidden = imageValidationResult.valid;
  }

  const topKey = currentResult.top;
  $('top-label').textContent = CLASS_LABELS[topKey];
  $('top-score').textContent = (currentResult.topScore * 100).toFixed(1) + '%';
  $('latency').textContent = currentResult.latencyMs.toFixed(1) + ' ms';
  $('result-model-name').textContent = `${currentResult.modelName} (${currentResult.modelAccuracy})`;
  const prepEl = $('result-prep-info');
  if (prepEl) {
    prepEl.textContent = currentResult.prepInfo || 'Mặc định (Raw CXR)';
  }

  const confEl = $('confidence-tag');
  if (confEl) {
    const score = currentResult.topScore;
    if (score >= 0.75) {
      confEl.textContent = 'ĐỘ TIN CẬY CAO';
    } else if (score >= 0.50) {
      confEl.textContent = 'ĐỘ TIN CẬY TRUNG BÌNH';
    } else {
      confEl.textContent = 'ĐỘ TIN CẬY THẤP';
    }
  }

  const container = $('score-bars');
  container.replaceChildren();

  const keys = ['bacteria', 'normal', 'virus'];
  keys.forEach(key => {
    const row = document.createElement('div');
    row.className = 'bar-row' + (currentResult.top === key ? ' top' : '');

    const line = document.createElement('div');
    const label = document.createElement('span');
    const value = document.createElement('strong');
    label.textContent = CLASS_SHORT_NAMES[key];
    value.textContent = (currentResult.scores[key] * 100).toFixed(1) + '%';
    line.append(label, value);

    const track = document.createElement('div');
    const fill = document.createElement('div');
    track.className = 'bar-track';
    fill.className = 'bar-fill';
    fill.style.width = Math.min(100, Math.max(0, currentResult.scores[key] * 100)) + '%';
    track.append(fill);

    row.append(line, track);
    container.append(row);
  });

  renderClinicalCDS();
}

function downloadJSON(record) {
  const blob = new Blob([JSON.stringify(record, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `pulmolab-${record.modelKey}-${Date.now()}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('export-json').addEventListener('click', () => {
  if (currentResult) downloadJSON(currentResult);
});

function renderHistory() {
  $('history-summary').textContent = sessionHistory.length
    ? `${sessionHistory.length} lượt phân tích trong phiên này`
    : 'Chưa có lượt phân tích nào';
  $('clear-history').disabled = !sessionHistory.length;

  const list = $('history-list');
  list.replaceChildren();

  if (!sessionHistory.length) {
    const empty = document.createElement('div');
    empty.className = 'history-empty';
    empty.textContent = 'Kết quả các lượt phân tích ảnh X-quang của bạn sẽ hiển thị tại đây.';
    list.append(empty);
    return;
  }

  sessionHistory.forEach((record, index) => {
    const row = document.createElement('article');
    row.className = 'history-row';

    const text = document.createElement('div');
    const title = document.createElement('strong');
    title.textContent = record.filename;

    const info = document.createElement('p');
    info.textContent = `${CLASS_SHORT_NAMES[record.top]} · ${(record.topScore * 100).toFixed(1)}% · ${record.modelName} · ${record.latencyMs.toFixed(0)} ms · ${new Date(record.createdAt).toLocaleTimeString('vi-VN')}`;

    const actions = document.createElement('div');
    actions.className = 'history-actions';

    const button = document.createElement('button');
    button.className = 'secondary';
    button.textContent = '↓ Tải JSON';
    button.addEventListener('click', () => downloadJSON(record));

    const delBtn = document.createElement('button');
    delBtn.className = 'history-delete-btn';
    delBtn.textContent = '✕ Xóa';
    delBtn.title = 'Xóa lượt phân tích này';
    delBtn.addEventListener('click', () => {
      sessionHistory.splice(index, 1);
      updateHistoryIndicators();
      renderHistory();
    });

    actions.append(button, delBtn);
    text.append(title, info);
    row.append(text, actions);
    list.append(row);
  });
}

$('clear-history').addEventListener('click', clearAllHistory);
if ($('quick-clear-history')) {
  $('quick-clear-history').addEventListener('click', clearAllHistory);
}

// Zoom modal with preprocessing and heatmap overlay support
$('zoom').addEventListener('click', () => {
  const canvas = document.createElement('canvas');
  canvas.width = $('xray').naturalWidth;
  canvas.height = $('xray').naturalHeight;
  const ctx = canvas.getContext('2d');

  const hasVisualFilters = preprocessingConfig.clahe || preprocessingConfig.unsharp || preprocessingConfig.invert;
  if (hasVisualFilters && !$('processed-canvas').hidden) {
    ctx.drawImage($('processed-canvas'), 0, 0, canvas.width, canvas.height);
  } else {
    ctx.drawImage($('xray'), 0, 0);
  }

  // If heatmap is enabled, overlay it onto zoom canvas
  if (!$('heatmap-canvas').hidden) {
    ctx.globalAlpha = $('heatmap-opacity').value / 100;
    ctx.drawImage($('heatmap-canvas'), 0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = 1.0;
  }

  $('zoom-image').src = canvas.toDataURL('image/jpeg', 0.92);
  $('zoom-dialog').showModal();
});
$('close-zoom').addEventListener('click', () => $('zoom-dialog').close());

// -------------------------------------------------------------
// Live Camera Capture Logic
// -------------------------------------------------------------
let cameraStream = null;

async function startCamera(selectedDeviceId = null) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError('Trình duyệt hoặc thiết bị này không hỗ trợ Camera API (WebRTC).');
    return;
  }

  try {
    stopCamera();

    const videoEl = $('camera-video');
    const constraints = {
      video: selectedDeviceId
        ? { deviceId: { exact: selectedDeviceId } }
        : {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1920 },
            height: { ideal: 1080 }
          }
    };

    cameraStream = await navigator.mediaDevices.getUserMedia(constraints);
    videoEl.srcObject = cameraStream;
    await videoEl.play();

    // Populate camera selector if multiple cameras exist
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter(d => d.kind === 'videoinput');
      const selectEl = $('camera-select');
      selectEl.innerHTML = '';
      videoDevices.forEach((device, index) => {
        const opt = document.createElement('option');
        opt.value = device.deviceId;
        opt.textContent = device.label || `Camera ${index + 1}`;
        if (selectedDeviceId && device.deviceId === selectedDeviceId) {
          opt.selected = true;
        }
        selectEl.appendChild(opt);
      });
      selectEl.parentElement.hidden = videoDevices.length <= 1;
    } catch (devErr) {
      console.warn('Could not enumerate video devices:', devErr);
    }

    $('camera-dialog').showModal();
  } catch (err) {
    console.error('Camera access error:', err);
    showError('Không thể mở Camera: ' + (err.message || 'Bị từ chối quyền truy cập hoặc thiết bị đang bận.'));
    stopCamera();
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }
  const videoEl = $('camera-video');
  if (videoEl) {
    videoEl.srcObject = null;
  }
}

function captureFromCamera() {
  const videoEl = $('camera-video');
  if (!videoEl || !cameraStream) return;

  const width = videoEl.videoWidth || 1280;
  const height = videoEl.videoHeight || 960;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(videoEl, 0, 0, width, height);

  canvas.toBlob(blob => {
    if (!blob) {
      showError('Không thể ghi lại ảnh chụp từ Camera.');
      return;
    }
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
    const fileName = `Camera_CXR_${timestamp}.jpg`;
    loadImage(blob, fileName);
    stopCamera();
    $('camera-dialog').close();
  }, 'image/jpeg', 0.95);
}

// Camera Event Listeners
if ($('open-camera-btn')) $('open-camera-btn').addEventListener('click', () => startCamera());
if ($('camera-reopen')) $('camera-reopen').addEventListener('click', () => startCamera());
if ($('close-camera')) $('close-camera').addEventListener('click', () => {
  stopCamera();
  $('camera-dialog').close();
});
if ($('camera-dialog')) $('camera-dialog').addEventListener('close', stopCamera);
if ($('camera-select')) $('camera-select').addEventListener('change', e => startCamera(e.target.value));
if ($('capture-button')) $('capture-button').addEventListener('click', captureFromCamera);

// Retry on engine status click if error
$('engine-status').addEventListener('click', () => {
  if (!engineReady) {
    loadModel(currentModelKey);
  }
});

// -------------------------------------------------------------
// Hospital-grade Medical PDF Report Generator with QR Code
// -------------------------------------------------------------
async function generateMedicalReport() {
  if (!currentResult || !imageReady) return;
  try {
    const report = $('print-report');
    report.replaceChildren();

    const caseId = 'PL-CXR-' + new Date().getFullYear() + '-' + Math.floor(100000 + Math.random() * 900000);
    const now = new Date();
    const dateStr = now.toLocaleDateString('vi-VN');
    const timeStr = now.toLocaleTimeString('vi-VN');

    const classOrder = Array.isArray(currentResult.order) && currentResult.order.length
      ? currentResult.order
      : ['bacteria', 'normal', 'virus'];
    const clinical = currentResult.clinical || getClinicalContext();
    const cds = currentResult.cds || buildClinicalRecommendations(currentResult.top, currentResult.scores, clinical);

    // 1. Prepare Original / Preprocessed Image for Report
    const origCanvas = document.createElement('canvas');
    origCanvas.width = $('xray').naturalWidth || 500;
    origCanvas.height = $('xray').naturalHeight || 500;
    const origCtx = origCanvas.getContext('2d');

    const hasVisualFilters = preprocessingConfig.clahe || preprocessingConfig.unsharp || preprocessingConfig.invert;
    if (hasVisualFilters && !$('processed-canvas').hidden) {
      origCtx.drawImage($('processed-canvas'), 0, 0, origCanvas.width, origCanvas.height);
    } else {
      origCtx.drawImage($('xray'), 0, 0, origCanvas.width, origCanvas.height);
    }
    const origDataUrl = origCanvas.toDataURL('image/jpeg', 0.88);

    // 2. Prepare Heatmap Overlaid Image
    const heatCanvas = document.createElement('canvas');
    heatCanvas.width = origCanvas.width;
    heatCanvas.height = origCanvas.height;
    const heatCtx = heatCanvas.getContext('2d');
    heatCtx.drawImage(origCanvas, 0, 0);

    const hasHeatmap = !$('heatmap-canvas').hidden && currentResult.top !== 'normal';
    if (hasHeatmap) {
      heatCtx.globalAlpha = 0.75;
      heatCtx.drawImage($('heatmap-canvas'), 0, 0, heatCanvas.width, heatCanvas.height);
      heatCtx.globalAlpha = 1.0;
    }
    const heatDataUrl = heatCanvas.toDataURL('image/jpeg', 0.88);

    // 3. Assemble Report HTML Structure (HTML-escaped)
    const page = document.createElement('div');
    page.className = 'report-page';

    const isAbnormal = currentResult.top !== 'normal';
    const topPercent = (currentResult.topScore * 100).toFixed(1);
    const safeFilename = escapeHTML(currentResult.filename);
    const safeModelName = escapeHTML(currentResult.modelName);
    const safePrepInfo = escapeHTML(currentResult.prepInfo || 'Mặc định (Raw CXR)');
    const safeClinicalSummary = escapeHTML(formatClinicalSummary(clinical));
    const safeCdsBadge = escapeHTML(cds.badge);
    const safeCdsSummary = escapeHTML(cds.summary);
    const safeCdsAlert = cds.alertBanner ? `<p style="color:#991b1b;font-weight:700;margin:0 0 4px;">${escapeHTML(cds.alertBanner)}</p>` : '';
    const safeCdsSteps = (cds.steps || []).map(s => `<li>${escapeHTML(s)}</li>`).join('');

    page.innerHTML = `
      <header class="report-header">
        <div class="report-org">
          <div class="report-logo">P</div>
          <div class="report-org-title">
            <h1>PULMOLAB CLINICAL RESEARCH &amp; EDGEML AI</h1>
            <p>HỆ THỐNG TRÍ TUỆ NHÂN TẠO HỖ TRỢ PHÂN LOẠI X-QUANG PHỔI TẠI THIẾT BỊ BIÊN</p>
          </div>
        </div>
        <div class="report-case-badge">
          <span class="case-id-tag">MÃ HỒ SƠ: ${caseId}</span>
          <span class="case-date">Ngày lập: ${dateStr} ${timeStr}</span>
        </div>
      </header>

      <div class="report-meta-grid">
        <div class="meta-field">
          <span>Tệp ảnh đầu vào</span>
          <strong>${safeFilename}</strong>
        </div>
        <div class="meta-field">
          <span>Độ phân giải phim</span>
          <strong>${$('xray').naturalWidth} × ${$('xray').naturalHeight} px</strong>
        </div>
        <div class="meta-field">
          <span>Kiến trúc mô hình</span>
          <strong>${safeModelName}</strong>
        </div>
        <div class="meta-field">
          <span>Tiền xử lý dữ liệu</span>
          <strong>${safePrepInfo}</strong>
        </div>
      </div>

      <div class="report-clinical-box">
        <strong>Thông tin lâm sàng đầu vào:</strong> ${safeClinicalSummary}
      </div>

      <div class="report-section-title">HÌNH ẢNH ĐỐI CHIẾU LÂM SÀNG (DUAL COMPARISON BOARD)</div>

      <div class="report-images-grid">
        <div class="report-img-card">
          <img src="${origDataUrl}" alt="Ảnh X-quang đầu vào">
          <div class="report-img-caption">
            <span>HÌNH 1: ẢNH X-QUANG ĐẦU VÀO</span>
            <small>${safePrepInfo}</small>
          </div>
        </div>
        <div class="report-img-card">
          <img src="${heatDataUrl}" alt="Ảnh bản đồ nhiệt">
          <div class="report-img-caption">
            <span>HÌNH 2: BẢN ĐỒ NHIỆT ĐỊNH VỊ VÙNG VIÊM</span>
            <small>${hasHeatmap ? 'Saliency Heatmap Active' : 'Không có ổ viêm'}</small>
          </div>
        </div>
      </div>

      <div class="report-scale-strip">
        <span>Thang nhiệt độ tổn thương:</span>
        <div class="report-scale-gradient"></div>
        <span>0% (Bình thường) → 100% (Đông đặc / Thâm nhiễm phế nang cao)</span>
      </div>

      <div class="report-result-banner ${isAbnormal ? 'banner-abnormal' : ''}">
        <div class="banner-label">
          <small>KẾT LUẬN SƠ BỘ TỪ MÔ HÌNH HỌC SÂU BIÊN</small>
          <strong>${CLASS_LABELS[currentResult.top]}</strong>
        </div>
        <div class="banner-score">
          <strong>${topPercent}%</strong>
          <span>Độ tin cậy Softmax</span>
        </div>
      </div>

      <div class="report-section-title">BẢNG PHÂN BỐ XÁC SUẤT ĐA LỚP</div>

      <table class="report-table">
        <thead>
          <tr>
            <th style="width: 32%;">Bệnh lý / Trạng thái</th>
            <th style="width: 18%;">Xác suất</th>
            <th style="width: 32%;">Biểu đồ định lượng</th>
            <th style="width: 18%;">Đánh giá tham khảo</th>
          </tr>
        </thead>
        <tbody>
          ${classOrder.map(key => {
            const score = currentResult.scores[key] || 0;
            const pct = (score * 100).toFixed(1);
            const isTop = key === currentResult.top;
            return `
              <tr style="${isTop ? 'font-weight: 700; background: #fafafa;' : ''}">
                <td>${CLASS_LABELS[key]}</td>
                <td>${pct}%</td>
                <td>
                  <div class="report-bar-wrap">
                    <div class="report-bar-bg">
                      <div class="report-bar-fill ${key !== 'normal' ? 'fill-red' : ''}" style="width: ${pct}%;"></div>
                    </div>
                  </div>
                </td>
                <td>${isTop ? (key === 'normal' ? 'Nhu mô thông khí tốt' : 'Nghi ngờ tổn thương cao') : 'Nguy cơ thấp'}</td>
              </tr>
            `;
          }).join('')}
        </tbody>
      </table>

      <div class="report-cds-box ${cds.level === 'urgent' ? 'report-cds-urgent' : ''}">
        <strong>GỢI Ý BƯỚC TIẾP THEO (${safeCdsBadge}):</strong> ${safeCdsSummary}
        ${safeCdsAlert}
        <ul>${safeCdsSteps}</ul>
      </div>

      <footer class="report-footer">
        <div id="report-qr-element" class="report-qr-box"></div>
        <div class="report-disclaimer-box">
          <p><strong>XÁC THỰC MÃ QR:</strong> Quét mã để tra cứu chứng chỉ suy luận EdgeML gốc trên hệ thống trực tuyến.</p>
          <p><strong>TUYÊN BỐ MIỄN TRỪ:</strong> Phiếu kết quả này được tạo tự động bởi hệ thống AI nhúng biên phục vụ nghiên cứu khoa học kỹ thuật. Kết quả không thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa chẩn đoán hình ảnh.</p>
          <p><strong>BẢO MẬT:</strong> 100% dữ liệu xử lý bằng WebAssembly trong bộ nhớ máy khách. Không lưu trữ thông tin bệnh nhân trên máy chủ.</p>
        </div>
        <div class="report-signature-box">
          <div class="report-stamp">PULMOLAB AI VERIFIED</div>
          <div class="report-sign-title">HỆ THỐNG PHÂN TÍCH BIÊN</div>
          <small style="color: #718096; font-size: 8.5px;">Phiên bản v2.0 (80.25%)</small>
        </div>
      </footer>
    `;

    report.appendChild(page);

    // Generate QR Code
    const qrContainer = $('report-qr-element');
    const verifyUrl = `${window.location.origin}${window.location.pathname}?case=${encodeURIComponent(caseId)}&top=${encodeURIComponent(currentResult.top)}`;
    try {
      if (typeof QRCode !== 'undefined') {
        new QRCode(qrContainer, {
          text: verifyUrl,
          width: 78,
          height: 78,
          colorDark: '#0f4c3a',
          colorLight: '#ffffff',
          correctLevel: QRCode.CorrectLevel.M
        });
      }
    } catch (qrErr) {
      console.warn('QR Code generation failed:', qrErr);
    }

    // Allow images and QR to finish painting before triggering print dialog
    setTimeout(() => {
      window.print();
    }, 250);
  } catch (err) {
    console.error('Error generating medical report:', err);
    showError('Không thể tạo phiếu kết quả PDF: ' + err.message);
  }
}

$('print').addEventListener('click', generateMedicalReport);

// -------------------------------------------------------------
// Application Initialization
// -------------------------------------------------------------
window.addEventListener('DOMContentLoaded', () => {
  updatePreprocessingStatusUI();
  loadModel('mobilenetv2_float32');
});
