#target photoshop

/* Photoshop 2022-compatible host bridge. Keep this file ES3-compatible. */
if (typeof JSON === "undefined") JSON = {};
if (typeof JSON.parse !== "function") {
  JSON.parse = function (text) {
    // Input comes only from this local plugin/engine bridge.
    return eval("(" + text + ")");
  };
}
if (typeof JSON.stringify !== "function") {
  JSON.stringify = function (value) {
    function quote(text) {
      return '"' + String(text)
        .replace(/\\/g, "\\\\")
        .replace(/"/g, '\\"')
        .replace(/\r/g, "\\r")
        .replace(/\n/g, "\\n")
        .replace(/\t/g, "\\t") + '"';
    }
    function encode(item) {
      var kind;
      var values;
      var key;
      var index;
      if (item === null) return "null";
      kind = typeof item;
      if (kind === "string") return quote(item);
      if (kind === "number") return isFinite(item) ? String(item) : "null";
      if (kind === "boolean") return item ? "true" : "false";
      if (item instanceof Array) {
        values = [];
        for (index = 0; index < item.length; index++) values.push(encode(item[index]));
        return "[" + values.join(",") + "]";
      }
      if (kind === "object") {
        values = [];
        for (key in item) {
          if (item.hasOwnProperty(key) && typeof item[key] !== "undefined" && typeof item[key] !== "function") {
            values.push(quote(key) + ":" + encode(item[key]));
          }
        }
        return "{" + values.join(",") + "}";
      }
      return "null";
    }
    return encode(value);
  };
}

$._ext = $._ext || {};

$._ext._reply = function (value) {
  return JSON.stringify({ ok: true, value: value });
};

$._ext._error = function (message) {
  return JSON.stringify({ ok: false, error: String(message) });
};

$._ext.getDocumentSnapshot = function () {
  try {
    if (app.documents.length === 0) throw new Error("Mở một tài liệu Photoshop trước khi chạy.");
    var doc = app.activeDocument;
    var selection = null;
    try {
      var bounds = doc.selection.bounds;
      selection = {
        left: bounds[0].as("px"), top: bounds[1].as("px"),
        right: bounds[2].as("px"), bottom: bounds[3].as("px")
      };
      if (selection.right - selection.left < 2 || selection.bottom - selection.top < 2) selection = null;
    } catch (_noSelection) {}

    var duplicate = doc.duplicate();
    duplicate.flatten();
    var file = new File(Folder.temp.fsName + "/ai-auto-path-" + new Date().getTime() + ".png");
    var saveOptions = new PNGSaveOptions();
    duplicate.saveAs(file, saveOptions, true, Extension.LOWERCASE);
    duplicate.close(SaveOptions.DONOTSAVECHANGES);
    return $._ext._reply({ path: file.fsName, width: doc.width.as("px"), height: doc.height.as("px"), selection: selection });
  } catch (error) {
    return $._ext._error(error.message || error);
  }
};

$._ext._writePathResult = function (result) {
    if (app.documents.length === 0) throw new Error("Tài liệu Photoshop đã bị đóng.");
    if (!result.paths || result.paths.length === 0) throw new Error("AI engine không trả về path.");
    var doc = app.activeDocument;
    var pathName = "AI Auto Path";
    // Photoshop's legacy PathPointInfo numeric arrays are always measured in
    // PostScript points (1/72 inch), not document pixels and not the current
    // ruler preference. At 300 ppi, assigning a JSON pixel directly enlarges
    // and offsets the path by 300/72. Convert explicitly so a path maps to the
    // same pixels at every document resolution.
    var pixelToPoint = 72.0 / Number(doc.resolution);
    function pathCoordinate(pixelPair) {
      return [
        Number(pixelPair[0]) * pixelToPoint,
        Number(pixelPair[1]) * pixelToPoint
      ];
    }
    try { doc.pathItems.getByName(pathName).remove(); } catch (_missingPath) {}

    var subPaths = [];
    for (var index = 0; index < result.paths.length; index++) {
      var sourcePath = result.paths[index];
      // Photoshop supports a closed two-knot cubic lens/capsule. Japanese
      // production samples use these for small chain/fibre details.
      if (!sourcePath.points || sourcePath.points.length < 2) continue;
      var subPath = new SubPathInfo();
      subPath.closed = sourcePath.closed !== false;
      if (sourcePath.operation === "subtract") subPath.operation = ShapeOperation.SHAPESUBTRACT;
      else if (sourcePath.operation === "intersect") subPath.operation = ShapeOperation.SHAPEINTERSECT;
      else if (sourcePath.operation === "xor") subPath.operation = ShapeOperation.SHAPEXOR;
      else subPath.operation = ShapeOperation.SHAPEADD;
      subPath.entireSubPath = [];
      for (var pointIndex = 0; pointIndex < sourcePath.points.length; pointIndex++) {
        var sourcePoint = sourcePath.points[pointIndex];
        var point = new PathPointInfo();
        point.anchor = pathCoordinate(sourcePoint.anchor);
        point.leftDirection = pathCoordinate(sourcePoint.left);
        point.rightDirection = pathCoordinate(sourcePoint.right);
        point.kind = sourcePoint.kind === "smooth" ? PointKind.SMOOTHPOINT : PointKind.CORNERPOINT;
        subPath.entireSubPath.push(point);
      }
      subPaths.push(subPath);
    }
    if (subPaths.length === 0) throw new Error("Không có điểm path hợp lệ.");
    var created = doc.pathItems.add(pathName, subPaths);
    created.select();
    return $._ext._reply({
      name: pathName,
      subPathCount: subPaths.length,
      documentResolution: Number(doc.resolution),
      pixelToPoint: pixelToPoint
    });
};

$._ext.applyPath = function (serializedResult) {
  try {
    return $._ext._writePathResult(JSON.parse(serializedResult));
  } catch (error) {
    return $._ext._error(error.message || error);
  }
};

$._ext.applyPathObject = function (result) {
  try {
    return $._ext._writePathResult(result);
  } catch (error) {
    return $._ext._error(error.message || error);
  }
};
