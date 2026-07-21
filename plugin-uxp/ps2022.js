(function () {
  "use strict";

  function boot() {
  var state = { preview: null, job: null, result: null };
  var status = document.getElementById("status");
  var quality = document.getElementById("quality");
  var tokenInput = document.getElementById("engine-token");
  var urlInput = document.getElementById("engine-url");

  function setStatus(message, isError) {
    status.textContent = message;
    status.className = isError ? "status error" : "status";
  }

  function setBusy(busy) {
    var buttons = document.querySelectorAll("button, sp-button");
    var index;
    for (index = 0; index < buttons.length; index += 1) buttons[index].disabled = busy;
  }

  function showQuality(result) {
    var q = result.quality || {};
    var parts = [
      "Quality " + q.qualityScore,
      "P95 " + q.boundaryErrorP95 + " px"
    ];
    if (typeof q.boundaryErrorP99 === "number") parts.push("P99 " + q.boundaryErrorP99 + " px");
    if (typeof q.boundaryHausdorff === "number") parts.push("Hausdorff " + q.boundaryHausdorff + " px");
    if (typeof q.topologyMatch === "boolean") parts.push(q.topologyMatch ? "Topology OK" : "Topology mismatch");
    parts.push(q.anchorCount + " anchors");
    quality.textContent = parts.join(" · ") +
      ((q.warnings && q.warnings.length) ? "\n" + q.warnings.join("\n") : "");
  }

  function baseUrl() {
    return String(urlInput.value || "http://127.0.0.1:8766").replace(/\/$/, "");
  }

  function request(method, path, body, authenticated) {
    var headers = {};
    var options = { method: method, headers: headers };
    if (body !== null && body !== undefined) {
      headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    if (authenticated !== false) {
      if (!tokenInput.value) return Promise.reject(new Error("Enter the local engine token."));
      headers["X-Auto-Path-Token"] = tokenInput.value;
    }
    return fetch(baseUrl() + path, options).then(function (response) {
      return response.text().then(function (text) {
        var value = text ? JSON.parse(text) : null;
        if (!response.ok) throw new Error((value && value.detail) || ("Engine HTTP " + response.status));
        return value;
      });
    });
  }

  function toBase64(bytes) {
    var chunkSize = 16384;
    var binary = "";
    var start;
    var slice;
    var index;
    for (start = 0; start < bytes.length; start += chunkSize) {
      slice = bytes.subarray(start, Math.min(start + chunkSize, bytes.length));
      for (index = 0; index < slice.length; index += 1) binary += String.fromCharCode(slice[index]);
    }
    return btoa(binary);
  }

  function readDocument() {
    var photoshop = require("photoshop");
    var document = photoshop.app.activeDocument;
    var width;
    var height;
    var targetSize;
    if (!document) return Promise.reject(new Error("Open a Photoshop document first."));
    width = Math.round(Number(document.width));
    height = Math.round(Number(document.height));
    targetSize = width >= height ? { width: Math.min(4096, width) } : { height: Math.min(4096, height) };
    setStatus("Reading Photoshop pixels…", false);
    return photoshop.imaging.getPixels({
      documentID: document.id,
      sourceBounds: { left: 0, top: 0, width: width, height: height },
      targetSize: targetSize,
      colorSpace: "RGB",
      componentSize: 8,
      applyAlpha: false
    }).then(function (pixelObject) {
      var imageData = pixelObject.imageData;
      return imageData.getData({ chunky: true }).then(function (bytes) {
        var components = Number(imageData.components);
        var bounds = pixelObject.sourceBounds;
        state.preview = {
          width: imageData.width,
          height: imageData.height,
          originalWidth: width,
          originalHeight: height,
          sourceBounds: { left: bounds.left, top: bounds.top, width: bounds.width || (bounds.right - bounds.left), height: bounds.height || (bounds.bottom - bounds.top) },
          pyramidLevel: pixelObject.level || 0,
          channels: components,
          componentSize: 8,
          encoding: "base64-raw-chunky",
          data: toBase64(bytes)
        };
        imageData.dispose();
        setStatus("Document ready: " + width + " × " + height + " px.", false);
        return state.preview;
      });
    });
  }

  function waitFor(jobId, desired) {
    var deadline = Date.now() + 120000;
    function poll() {
      return request("GET", "/v1/jobs/" + encodeURIComponent(jobId), null, true).then(function (job) {
        setStatus(job.message || job.status, false);
        if (job.status === "failed") throw new Error(job.error || "AI engine failed.");
        if (job.status === desired) return job;
        if (Date.now() > deadline) throw new Error("AI engine timed out after 120 seconds.");
        return new Promise(function (resolve) { setTimeout(resolve, 400); }).then(poll);
      });
    }
    return poll();
  }

  function analyze() {
    var ready = state.preview ? Promise.resolve(state.preview) : readDocument();
    setBusy(true);
    return ready.then(function (preview) {
      setStatus("Submitting image to SAM2…", false);
      return request("POST", "/v1/jobs", { image: preview, mode: "auto", points: [], preset: "maximum" }, true);
    }).then(function (job) {
      state.job = job;
      return waitFor(job.id, "ready");
    }).then(function (job) {
      state.job = job;
      setStatus("SAM2 mask ready. Click Vectorize Path.", false);
    }).catch(function (error) {
      setStatus(error.message || String(error), true);
    }).then(function () { setBusy(false); });
  }

  function vectorize() {
    if (!state.job || state.job.status !== "ready") {
      setStatus("Analyze with SAM2 before vectorizing.", true);
      return;
    }
    setBusy(true);
    request("POST", "/v1/jobs/" + encodeURIComponent(state.job.id) + "/vectorize", {
      offsetPx: Number(document.getElementById("offset").value || 0),
      anchorDensity: document.getElementById("density").value,
      accuracy: document.getElementById("accuracy").value,
      keepHoles: document.getElementById("keep-holes").checked,
      minComponentArea: document.getElementById("path-profile").value === "jp-client-exact" ? 1 : 48,
      pathProfile: document.getElementById("path-profile").value
    }, true).then(function () {
      return waitFor(state.job.id, "completed");
    }).then(function () {
      return request("GET", "/v1/jobs/" + encodeURIComponent(state.job.id) + "/result", null, true);
    }).then(function (result) {
      state.result = result;
      showQuality(result);
      setStatus("Vector path ready. Writing native Photoshop Path…", false);
      return request("POST", "/v1/jobs/" + encodeURIComponent(state.job.id) + "/apply-photoshop", {}, true);
    }).then(function (applied) {
      setStatus("Created native path ‘" + applied.pathName + "’ with " + applied.anchorCount + " anchors.", false);
    }).catch(function (error) {
      setStatus(error.message || String(error), true);
    }).then(function () { setBusy(false); });
  }

  function exportJson() {
    var storage;
    if (!state.result) { setStatus("Vectorize a path before exporting.", true); return; }
    storage = require("uxp").storage.localFileSystem;
    storage.getFileForSaving("AUTO_MAIN.json", { types: ["json"] }).then(function (file) {
      if (!file) return;
      return file.write(JSON.stringify(state.result, null, 2)).then(function () { setStatus("Path JSON exported.", false); });
    }).catch(function (error) { setStatus(error.message || String(error), true); });
  }

  try {
    tokenInput.value = localStorage.getItem("autoPath.localToken") || "";
    urlInput.value = localStorage.getItem("autoPath.serviceUrl") || urlInput.value;
  } catch (_storageError) {}

  tokenInput.addEventListener("change", function () { try { localStorage.setItem("autoPath.localToken", tokenInput.value); } catch (_error) {} });
  urlInput.addEventListener("change", function () { try { localStorage.setItem("autoPath.serviceUrl", urlInput.value); } catch (_error) {} });
  document.getElementById("check-engine").addEventListener("click", function () {
    setBusy(true);
    request("GET", "/v1/health", null, false).then(function (health) {
      setStatus("Engine ready: " + health.model, false);
    }).catch(function (error) { setStatus(error.message || String(error), true); }).then(function () { setBusy(false); });
  });
  document.getElementById("read-document").addEventListener("click", function () {
    setBusy(true);
    readDocument().catch(function (error) { setStatus(error.message || String(error), true); }).then(function () { setBusy(false); });
  });
  document.getElementById("analyze").addEventListener("click", analyze);
  document.getElementById("vectorize").addEventListener("click", vectorize);
  document.getElementById("export-json").addEventListener("click", exportJson);
  setStatus("Controller v0.4.1 ready. Start the local engine, then click Check engine.", false);
  }

  if (document.getElementById("status")) {
    boot();
  } else if (document.addEventListener) {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    setTimeout(boot, 0);
  }
})();
