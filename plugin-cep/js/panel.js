(function () {
  "use strict";
  var cs = new CSInterface();
  var runButton = document.getElementById("run");
  var status = document.getElementById("status");
  var quality = document.getElementById("quality");
  var engineUrl = document.getElementById("engine-url");
  var token = document.getElementById("engine-token");
  var pathProfile = document.getElementById("path-profile");
  var nodeRequire = window.require;
  var fs = nodeRequire && nodeRequire("fs");
  var http = nodeRequire && nodeRequire("http");

  engineUrl.value = localStorage.getItem("autoPathEngineUrl") || engineUrl.value;
  token.value = localStorage.getItem("autoPathToken") || "";

  function setStatus(message) { status.textContent = message; }
  function setBusy(busy) { runButton.disabled = busy; }
  function safeJson(value) { try { return JSON.parse(value); } catch (_error) { throw new Error(value || "Host không phản hồi."); } }
  function host(script) {
    return new Promise(function (resolve, reject) {
      cs.evalScript(script, function (raw) {
        try {
          if (raw === "__AUTO_PATH_CEP_UNAVAILABLE__") throw new Error("CEP bridge không sẵn sàng.");
          var reply = safeJson(raw);
          if (!reply.ok) throw new Error(reply.error);
          resolve(reply.value);
        } catch (error) { reject(error); }
      });
    });
  }
  function api(method, path, body) {
    return new Promise(function (resolve, reject) {
      if (!http) { reject(new Error("CEP Node.js chưa được bật. Khởi động lại Photoshop sau khi cài extension.")); return; }
      var base = engineUrl.value.replace(/\/$/, "");
      var url = require("url").parse(base + path);
      var data = body ? JSON.stringify(body) : "";
      var request = http.request({ hostname: url.hostname, port: url.port, path: url.path, method: method, headers: {
        "Content-Type": "application/json", "Content-Length": Buffer.byteLength(data), "X-Auto-Path-Token": token.value
      } }, function (response) {
        var raw = "";
        response.setEncoding("utf8");
        response.on("data", function (chunk) { raw += chunk; });
        response.on("end", function () {
          try {
            var parsed = raw ? JSON.parse(raw) : {};
            if (response.statusCode < 200 || response.statusCode >= 300) throw new Error(parsed.detail || ("Engine HTTP " + response.statusCode));
            resolve(parsed);
          } catch (error) { reject(error); }
        });
      });
      request.on("error", reject);
      request.write(data);
      request.end();
    });
  }
  function pause(milliseconds) { return new Promise(function (resolve) { setTimeout(resolve, milliseconds); }); }
  function waitFor(jobId, expected) {
    var deadline = Date.now() + 120000;
    return (function poll() {
      return api("GET", "/v1/jobs/" + jobId).then(function (job) {
        setStatus(job.message || job.status);
        if (job.status === "failed") throw new Error(job.error || "AI engine thất bại.");
        if (job.status === expected) return job;
        if (Date.now() > deadline) throw new Error("AI engine quá thời gian chờ 120 giây.");
        return pause(500).then(poll);
      });
    })();
  }
  function showQuality(result) {
    var q = result.quality || {};
    var metrics = ["P95: " + q.boundaryErrorP95 + " px"];
    if (typeof q.boundaryErrorP99 === "number") metrics.push("P99: " + q.boundaryErrorP99 + " px");
    if (typeof q.boundaryHausdorff === "number") metrics.push("Hausdorff: " + q.boundaryHausdorff + " px");
    if (typeof q.topologyMatch === "boolean") metrics.push(q.topologyMatch ? "Topology: OK" : "Topology: mismatch");
    quality.textContent = "Model: " + (result.metadata && result.metadata.model || "unknown") + "\n" +
      "Quality: " + q.qualityScore + " | " + metrics.join(" | ") + " | Anchors: " + q.anchorCount +
      (q.warnings && q.warnings.length ? "\n" + q.warnings.join("\n") : "");
  }
  runButton.addEventListener("click", function () {
    setBusy(true); quality.textContent = "";
    localStorage.setItem("autoPathEngineUrl", engineUrl.value);
    localStorage.setItem("autoPathToken", token.value);
    host("$._ext.getDocumentSnapshot()")
      .then(function (snapshot) {
        if (!fs) throw new Error("CEP Node.js chưa được bật. Khởi động lại Photoshop sau khi cài extension.");
        setStatus("Đang xuất ảnh từ Photoshop…");
        var imageBase64 = fs.readFileSync(snapshot.path).toString("base64");
        try { fs.unlinkSync(snapshot.path); } catch (_cleanupError) {}
        var hasSelection = snapshot.selection !== null;
        return api("POST", "/v1/jobs/file", {
          imageBase64: imageBase64, originalWidth: snapshot.width, originalHeight: snapshot.height,
          mode: hasSelection ? "box" : "auto", points: [], box: hasSelection ? snapshot.selection : null, preset: "maximum"
        });
      })
      .then(function (job) { setStatus("SAM2 đang phân đoạn…"); return waitFor(job.id, "ready"); })
      .then(function (job) {
        setStatus("Đang tạo đường Pen Tool…");
        var exact = pathProfile.value === "jp-client-exact";
        return api("POST", "/v1/jobs/" + job.id + "/vectorize", {
          offsetPx: 0,
          anchorDensity: "normal",
          accuracy: "maximum",
          keepHoles: true,
          minComponentArea: exact ? 1 : 48,
          pathProfile: pathProfile.value
        });
      })
      .then(function (job) { return waitFor(job.id, "completed"); })
      .then(function (job) { return api("GET", "/v1/jobs/" + job.id + "/result"); })
      .then(function (result) {
        showQuality(result);
        return host("$._ext.applyPath(" + JSON.stringify(JSON.stringify(result)) + ")");
      })
      .then(function (created) { setStatus("Đã tạo ‘" + created.name + "’ trong Paths."); })
      .catch(function (error) { setStatus("Lỗi: " + (error.message || error)); })
      .then(function () { setBusy(false); });
  });
})();
