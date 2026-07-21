import type { PreviewRead } from "../photoshop/imaging";
import {
  AutoPathController,
  type AnalyzeOptions,
  type PathOptions
} from "../state/controller";
import { formatQualitySummary } from "./quality";

type ElementId =
  | "service-url" | "token" | "mode" | "preset" | "offset" | "offset-value" | "density" | "accuracy" | "path-profile"
  | "keep-holes" | "min-area" | "prompt-label" | "preview" | "mask-preview"
  | "status" | "result" | "load-preview" | "health" | "analyze" | "create-path"
  | "refine" | "create-selection" | "set-clipping" | "export-svg" | "export-json" | "clear-prompts";

function element<T extends HTMLElement>(root: HTMLElement, id: ElementId): T {
  const found = root.querySelector(`#${id}`);
  if (!found) throw new Error(`Panel element #${id} is missing.`);
  return found as T;
}

function inputValue(root: HTMLElement, id: ElementId): string {
  return element<HTMLInputElement | HTMLSelectElement>(root, id).value;
}

function readAnalyzeOptions(root: HTMLElement): AnalyzeOptions {
  return {
    mode: inputValue(root, "mode") as AnalyzeOptions["mode"],
    preset: inputValue(root, "preset"),
    accuracy: inputValue(root, "accuracy") as AnalyzeOptions["accuracy"]
  };
}

function readPathOptions(root: HTMLElement): PathOptions {
  return {
    offsetPx: Number(inputValue(root, "offset")),
    anchorDensity: inputValue(root, "density") as PathOptions["anchorDensity"],
    accuracy: inputValue(root, "accuracy") as PathOptions["accuracy"],
    keepHoles: element<HTMLInputElement>(root, "keep-holes").checked,
    minComponentArea: Math.max(0, Number(inputValue(root, "min-area")) || 0),
    pathProfile: inputValue(root, "path-profile") as PathOptions["pathProfile"]
  };
}

function renderPreview(canvas: HTMLCanvasElement, preview: PreviewRead): void {
  canvas.width = preview.payload.width;
  canvas.height = preview.payload.height;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas is unavailable in this UXP runtime.");
  // Copy into an ArrayBuffer-backed view; DOM's ImageData type rejects a
  // potentially SharedArrayBuffer-backed typed array in current TypeScript.
  const imageBytes = new Uint8ClampedArray(preview.rgba.length);
  imageBytes.set(preview.rgba);
  context.putImageData(new ImageData(imageBytes, preview.payload.width, preview.payload.height), 0, 0);
  canvas.classList.remove("hidden");
}

function displayError(root: HTMLElement, error: unknown): void {
  const message = error instanceof Error ? error.message : String(error);
  element<HTMLElement>(root, "status").textContent = `Error: ${message}`;
}

function displayResult(root: HTMLElement, result: Parameters<typeof formatQualitySummary>[0]): void {
  element<HTMLElement>(root, "result").textContent = formatQualitySummary(result);
}

function canvasPoint(event: PointerEvent, canvas: HTMLCanvasElement): { x: number; y: number } {
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(canvas.width - 1, ((event.clientX - rect.left) / rect.width) * canvas.width)),
    y: Math.max(0, Math.min(canvas.height - 1, ((event.clientY - rect.top) / rect.height) * canvas.height))
  };
}

export function mountPanel(root: HTMLElement): void {
  root.innerHTML = `
    <main class="panel">
      <h1 class="title">AI AUTO PATH</h1>
      <div class="field wide"><label for="service-url">Local engine URL</label><input id="service-url" value="http://127.0.0.1:8766" autocomplete="off" /></div>
      <div class="field wide"><label for="token">Local engine token</label><input id="token" type="password" autocomplete="off" placeholder="AUTO_PATH_TOKEN" /></div>
      <div class="buttons"><button id="health" class="secondary">Check engine</button><button id="load-preview" class="secondary">Load preview</button></div>
      <div class="grid">
        <div class="field"><label for="mode">Mode</label><select id="mode"><option value="auto">Auto Subject</option><option value="click">Click Select</option><option value="box">Box Select</option></select></div>
        <div class="field"><label for="preset">Preset</label><select id="preset"><option value="product">Product</option><option value="jewelry">Jewelry</option><option value="footwear">Footwear</option><option value="custom">Custom</option></select></div>
        <div class="field"><label for="offset">Offset <span id="offset-value">0 px</span></label><input id="offset" type="range" min="-3" max="3" value="0" step="1" /></div>
        <div class="field"><label for="density">Anchors</label><select id="density"><option value="sparse">Sparse</option><option value="normal">Normal</option><option value="dense">Dense</option></select></div>
        <div class="field"><label for="accuracy">Quality</label><select id="accuracy"><option value="fast">Fast</option><option value="balanced">Balanced</option><option value="maximum" selected>Maximum / Pen Tool</option></select></div>
        <div class="field"><label for="path-profile">Profile</label><select id="path-profile"><option value="jp-client-exact" selected>JP Client Exact</option><option value="compact">Compact Pen Tool</option></select></div>
        <div class="field"><label for="min-area">Ignore under px</label><input id="min-area" type="number" min="0" value="64" /></div>
      </div>
      <div class="checks"><label><input id="keep-holes" type="checkbox" checked /> Keep holes</label><label for="prompt-label">Click label <select id="prompt-label"><option value="foreground">Foreground</option><option value="background">Background</option></select></label></div>
      <p class="small">Load preview; click for Click Select or drag for Box Select. Coordinates stay in original document pixels.</p>
      <canvas id="preview" class="hidden"></canvas>
      <button id="clear-prompts" class="secondary">Clear prompts</button>
      <div class="buttons"><button id="analyze">Analyze</button><button id="refine" class="secondary">Refine mask</button></div>
      <button id="create-path">Create Path</button>
      <div class="buttons"><button id="create-selection" class="secondary">Make selection</button><button id="set-clipping" class="secondary">Set clipping path</button></div>
      <img id="mask-preview" class="hidden" alt="Segmentation mask preview" />
      <div id="result" class="result">No result yet.</div>
      <div class="buttons"><button id="export-svg" class="secondary">Export SVG</button><button id="export-json" class="secondary">Export JSON</button></div>
      <div id="status" class="status" role="status">Start the local AI Engine, then check its health.</div>
    </main>`;

  const status = element<HTMLElement>(root, "status");
  const canvas = element<HTMLCanvasElement>(root, "preview");
  const maskPreview = element<HTMLImageElement>(root, "mask-preview");
  const token = element<HTMLInputElement>(root, "token");
  const serviceUrl = element<HTMLInputElement>(root, "service-url");
  token.value = localStorage.getItem("autoPath.localToken") ?? "";
  serviceUrl.value = localStorage.getItem("autoPath.serviceUrl") ?? serviceUrl.value;
  let boxStart: { x: number; y: number } | undefined;

  const controller = new AutoPathController({
    onStatus(message, progress) {
      status.textContent = progress === undefined ? message : `${message} (${Math.round(progress * 100)}%)`;
    },
    onPreview(preview) {
      renderPreview(canvas, preview);
    },
    onMask(dataUrl) {
      if (dataUrl) {
        maskPreview.src = dataUrl;
        maskPreview.classList.remove("hidden");
      } else {
        maskPreview.removeAttribute("src");
        maskPreview.classList.add("hidden");
      }
    },
    onResult(result) { displayResult(root, result); }
  }, token.value, serviceUrl.value);

  const invoke = (action: () => Promise<unknown>) => () => action().catch((error) => displayError(root, error));
  token.addEventListener("change", () => {
    localStorage.setItem("autoPath.localToken", token.value);
    controller.setEndpoint(serviceUrl.value, token.value);
  });
  serviceUrl.addEventListener("change", () => {
    localStorage.setItem("autoPath.serviceUrl", serviceUrl.value);
    controller.setEndpoint(serviceUrl.value, token.value);
  });
  element<HTMLInputElement>(root, "offset").addEventListener("input", () => {
    element<HTMLElement>(root, "offset-value").textContent = `${inputValue(root, "offset")} px`;
  });
  element<HTMLButtonElement>(root, "health").addEventListener("click", invoke(() => controller.health()));
  element<HTMLButtonElement>(root, "load-preview").addEventListener("click", invoke(() => controller.loadPreview(inputValue(root, "accuracy") as AnalyzeOptions["accuracy"])));
  element<HTMLButtonElement>(root, "clear-prompts").addEventListener("click", () => controller.clearPrompts());
  element<HTMLButtonElement>(root, "analyze").addEventListener("click", invoke(() => controller.analyze(readAnalyzeOptions(root))));
  element<HTMLButtonElement>(root, "refine").addEventListener("click", invoke(() => controller.refine()));
  element<HTMLButtonElement>(root, "create-path").addEventListener("click", invoke(async () => {
    await controller.createPath(readPathOptions(root));
  }));
  element<HTMLButtonElement>(root, "create-selection").addEventListener("click", invoke(() => controller.createSelection()));
  element<HTMLButtonElement>(root, "set-clipping").addEventListener("click", invoke(() => controller.setClippingPath()));
  element<HTMLButtonElement>(root, "export-svg").addEventListener("click", invoke(() => controller.exportSvg()));
  element<HTMLButtonElement>(root, "export-json").addEventListener("click", invoke(() => controller.exportJson()));

  canvas.addEventListener("pointerdown", (event) => {
    const mode = inputValue(root, "mode");
    if (!controller.getPreview()) return;
    const point = canvasPoint(event, canvas);
    if (mode === "click") {
      controller.addPrompt(point.x, point.y, inputValue(root, "prompt-label") as "foreground" | "background");
    } else if (mode === "box") {
      boxStart = point;
      canvas.setPointerCapture(event.pointerId);
    }
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!boxStart || inputValue(root, "mode") !== "box") return;
    const point = canvasPoint(event, canvas);
    controller.setBox(boxStart.x, boxStart.y, point.x, point.y);
  });
  canvas.addEventListener("pointerup", (event) => {
    if (!boxStart || inputValue(root, "mode") !== "box") return;
    const point = canvasPoint(event, canvas);
    controller.setBox(boxStart.x, boxStart.y, point.x, point.y);
    boxStart = undefined;
    canvas.releasePointerCapture(event.pointerId);
  });
}
