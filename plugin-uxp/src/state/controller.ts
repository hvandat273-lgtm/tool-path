import { EngineClient, type EngineHealth } from "../api/engine-client";
import type {
  Accuracy,
  AnchorDensity,
  AutoPathResult,
  JobStatus,
  PathProfile,
  PromptBox,
  PromptPoint,
  SelectionMode
} from "../contracts";
import { readDocumentPreview, type PreviewRead } from "../photoshop/imaging";
import { createClippingPath, writeNativePath } from "../photoshop/path-writer";
import { makeSelectionFromPath } from "../photoshop/selection";
import { resultToSvg, saveText } from "../svg/exporter";

export interface AnalyzeOptions {
  mode: SelectionMode;
  preset: string;
  accuracy: Accuracy;
}

export interface PathOptions {
  offsetPx: number;
  anchorDensity: AnchorDensity;
  accuracy: Accuracy;
  keepHoles: boolean;
  minComponentArea: number;
  pathProfile?: PathProfile;
}

export interface ControllerEvents {
  onStatus(message: string, progress?: number): void;
  onPreview(preview: PreviewRead): void;
  onMask(maskDataUrl?: string): void;
  onResult(result: AutoPathResult): void;
}

export class AutoPathController {
  private client: EngineClient;
  private baseUrl: string;
  private preview?: PreviewRead;
  private job?: JobStatus;
  private result?: AutoPathResult;
  private points: PromptPoint[] = [];
  private box?: PromptBox;
  private previewAccuracy?: Accuracy;

  constructor(private readonly events: ControllerEvents, token = "", baseUrl = "http://127.0.0.1:8766") {
    this.baseUrl = baseUrl;
    this.client = new EngineClient(baseUrl, token);
  }

  setToken(token: string): void {
    this.client = new EngineClient(this.baseUrl, token);
  }

  setEndpoint(baseUrl: string, token: string): void {
    this.baseUrl = baseUrl;
    this.client = new EngineClient(baseUrl, token);
  }

  async health(): Promise<EngineHealth> {
    this.events.onStatus("Checking local AI Engine…");
    const health = await this.client.health();
    this.events.onStatus(`Engine ready — ${health.model}`);
    return health;
  }

  async loadPreview(accuracy: Accuracy = "maximum"): Promise<PreviewRead> {
    const maxEdge = { fast: 1280, balanced: 2048, maximum: 4096 }[accuracy];
    this.events.onStatus(`Reading Photoshop ${accuracy} preview…`);
    this.preview = await readDocumentPreview(maxEdge);
    this.previewAccuracy = accuracy;
    this.points = [];
    this.box = undefined;
    this.job = undefined;
    this.result = undefined;
    this.events.onPreview(this.preview);
    this.events.onMask(undefined);
    this.events.onStatus(`Preview ready: ${this.preview.payload.width} × ${this.preview.payload.height}`);
    return this.preview;
  }

  getPreview(): PreviewRead | undefined {
    return this.preview;
  }

  getPoints(): readonly PromptPoint[] {
    return this.points;
  }

  getBox(): PromptBox | undefined {
    return this.box;
  }

  addPrompt(previewX: number, previewY: number, label: PromptPoint["label"]): void {
    const preview = this.requirePreview();
    this.points.push({ ...this.previewToDocument(previewX, previewY, preview), label });
    this.events.onStatus(`${this.points.length} prompt point(s) added.`);
  }

  setBox(startX: number, startY: number, endX: number, endY: number): void {
    const preview = this.requirePreview();
    const start = this.previewToDocument(startX, startY, preview);
    const end = this.previewToDocument(endX, endY, preview);
    this.box = {
      left: Math.min(start.x, end.x),
      top: Math.min(start.y, end.y),
      right: Math.max(start.x, end.x),
      bottom: Math.max(start.y, end.y)
    };
    this.events.onStatus("Box prompt updated.");
  }

  clearPrompts(): void {
    this.points = [];
    this.box = undefined;
    this.events.onStatus("Prompts cleared.");
  }

  async analyze(options: AnalyzeOptions): Promise<JobStatus> {
    const rank = { fast: 0, balanced: 1, maximum: 2 };
    const { app } = require("photoshop");
    const activeDocument = app.activeDocument;
    const documentChanged = !activeDocument || !this.preview || activeDocument.id !== this.preview.documentId;
    if (documentChanged || !this.previewAccuracy || rank[this.previewAccuracy] < rank[options.accuracy]) {
      await this.loadPreview(options.accuracy);
    }
    if (options.mode === "click" && this.points.length === 0) {
      throw new Error("Load preview, then click a foreground point before Analyze.");
    }
    if (options.mode === "box" && !this.box) {
      throw new Error("Load preview, then drag a box before Analyze.");
    }
    const preview = this.requirePreview();
    this.events.onStatus("Submitting local segmentation job…", 0);
    this.job = await this.client.submitJob({
      image: preview.payload,
      mode: options.mode,
      points: this.points,
      box: this.box,
      preset: options.preset
    });
    this.job = await this.waitFor(this.job.id, ["ready", "failed"]);
    if (this.job.status === "failed") throw new Error(this.job.error ?? "Segmentation failed.");
    this.events.onMask(this.job.maskPreview);
    return this.job;
  }

  async refine(): Promise<JobStatus> {
    if (!this.job || !["ready", "completed"].includes(this.job.status)) {
      throw new Error("Analyze an image before adding correction prompts.");
    }
    if (this.points.length === 0 && !this.box) {
      throw new Error("Add a foreground/background point or a box before refining.");
    }
    this.result = undefined;
    this.events.onStatus("Applying local correction prompts…", 0);
    this.job = await this.client.refine(this.job.id, this.points, this.box);
    this.job = await this.waitFor(this.job.id, ["ready", "failed"]);
    if (this.job.status === "failed") throw new Error(this.job.error ?? "Mask refinement failed.");
    this.events.onMask(this.job.maskPreview);
    return this.job;
  }

  async createPath(options: PathOptions): Promise<AutoPathResult> {
    if (!this.job || this.job.status !== "ready") {
      throw new Error("Analyze an image successfully before creating a path.");
    }
    this.events.onStatus("Vectorizing mask…", 0);
    await this.client.vectorize(this.job.id, options);
    this.job = await this.waitFor(this.job.id, ["completed", "failed"]);
    if (this.job.status === "failed") throw new Error(this.job.error ?? "Vectorization failed.");
    this.result = await this.client.getResult(this.job.id);
    this.assertResultMatchesActiveDocument(this.result);
    this.events.onStatus("Writing editable Photoshop path…", 0.94);
    await writeNativePath(this.result);
    this.events.onResult(this.result);
    this.events.onStatus(`Created AUTO_MAIN with ${this.result.quality.anchorCount} anchors.`, 1);
    return this.result;
  }

  async createSelection(): Promise<void> {
    this.requireResult();
    await makeSelectionFromPath();
    this.events.onStatus("Selection created from AUTO_MAIN.");
  }

  async setClippingPath(): Promise<void> {
    this.requireResult();
    await createClippingPath();
    this.events.onStatus("AUTO_MAIN is now the clipping path.");
  }

  async exportSvg(): Promise<boolean> {
    const result = this.requireResult();
    const saved = await saveText("AUTO_MAIN.svg", resultToSvg(result));
    if (saved) this.events.onStatus("SVG exported.");
    return saved;
  }

  async exportJson(): Promise<boolean> {
    const saved = await saveText("AUTO_MAIN.json", JSON.stringify(this.requireResult(), null, 2));
    if (saved) this.events.onStatus("Path JSON exported.");
    return saved;
  }

  private async waitFor(jobId: string, terminal: JobStatus["status"][]): Promise<JobStatus> {
    const deadline = Date.now() + 120_000;
    while (Date.now() < deadline) {
      const status = await this.client.getJob(jobId);
      this.events.onStatus(status.message, status.progress);
      if (terminal.includes(status.status)) return status;
      await new Promise<void>((resolve) => setTimeout(resolve, 250));
    }
    throw new Error("Local AI Engine did not finish within two minutes.");
  }

  private previewToDocument(x: number, y: number, preview: PreviewRead): { x: number; y: number } {
    const { payload } = preview;
    const levelScale = 2 ** payload.pyramidLevel;
    const xAtLevel = payload.sourceBounds.left + (x / payload.width) * payload.sourceBounds.width;
    const yAtLevel = payload.sourceBounds.top + (y / payload.height) * payload.sourceBounds.height;
    return {
      x: Math.max(0, Math.min(payload.originalWidth - 1, xAtLevel * levelScale)),
      y: Math.max(0, Math.min(payload.originalHeight - 1, yAtLevel * levelScale))
    };
  }

  private assertResultMatchesActiveDocument(result: AutoPathResult): void {
    const { app } = require("photoshop");
    const document = app.activeDocument;
    if (!document || Math.round(Number(document.width)) !== result.width || Math.round(Number(document.height)) !== result.height) {
      throw new Error("The active document changed after analysis. Analyze it again before writing a path.");
    }
  }

  private requirePreview(): PreviewRead {
    if (!this.preview) throw new Error("Load a Photoshop preview first.");
    return this.preview;
  }

  private requireResult(): AutoPathResult {
    if (!this.result) throw new Error("Create AUTO_MAIN before exporting or applying it.");
    return this.result;
  }
}
