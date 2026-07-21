import { z } from "zod";

export type Point = [number, number];
export type PointKind = "smooth" | "corner";
export type ShapeOperation = "add" | "subtract" | "intersect" | "xor";
export type SelectionMode = "auto" | "click" | "box" | "selection";
export type AnchorDensity = "sparse" | "normal" | "dense";
export type Accuracy = "fast" | "balanced" | "maximum";
export type PathProfile = "compact" | "jp-client-exact";

export interface PathPoint {
  anchor: Point;
  left: Point;
  right: Point;
  kind: PointKind;
}

export interface VectorPath {
  name: string;
  closed: boolean;
  operation: ShapeOperation;
  points: PathPoint[];
}

export interface QualityReport {
  qualityScore: number;
  boundaryErrorP95: number;
  /** Optional so results from older engines remain valid. */
  boundaryErrorP99?: number;
  boundaryHausdorff?: number;
  topologyMatch?: boolean;
  meetsExactGeometry?: boolean;
  requiresReview?: boolean;
  orderedArcErrorP95?: number | null;
  orderedArcHausdorff?: number | null;
  anchorCount: number;
  lowConfidenceRegions: Array<{ x: number; y: number; width: number; height: number }>;
  warnings: string[];
}

export interface AutoPathResult {
  width: number;
  height: number;
  paths: VectorPath[];
  quality: QualityReport;
  metadata: {
    model: string;
    offsetPx: number;
    sourceHash?: string;
    accuracy?: Accuracy;
    pathProfile?: PathProfile;
    analysisScale?: number;
    segmentationConfidence?: number | null;
  };
}

export interface PromptPoint {
  x: number;
  y: number;
  label: "foreground" | "background";
}

export interface PromptBox {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface ImagePayload {
  width: number;
  height: number;
  originalWidth: number;
  originalHeight: number;
  sourceBounds: { left: number; top: number; width: number; height: number };
  pyramidLevel: number;
  channels: 3 | 4;
  componentSize: 8;
  encoding: "base64-raw-chunky";
  data: string;
}

export interface JobRequest {
  image: ImagePayload;
  mode: SelectionMode;
  points: PromptPoint[];
  box?: PromptBox;
  preset: string;
}

export interface VectorizeRequest {
  offsetPx: number;
  anchorDensity: AnchorDensity;
  accuracy: Accuracy;
  keepHoles: boolean;
  minComponentArea: number;
  pathProfile?: PathProfile;
}

export const autoPathResultSchema = z.object({
  width: z.number().positive(),
  height: z.number().positive(),
  paths: z.array(z.object({
    name: z.string().min(1),
    closed: z.boolean(),
    operation: z.enum(["add", "subtract", "intersect", "xor"]),
    points: z.array(z.object({
      anchor: z.tuple([z.number(), z.number()]),
      left: z.tuple([z.number(), z.number()]),
      right: z.tuple([z.number(), z.number()]),
      kind: z.enum(["smooth", "corner"])
    })).min(2)
  })).min(1),
  quality: z.object({
    qualityScore: z.number().min(0).max(100),
    boundaryErrorP95: z.number().nonnegative(),
    boundaryErrorP99: z.number().nonnegative().optional(),
    boundaryHausdorff: z.number().nonnegative().optional(),
    topologyMatch: z.boolean().optional(),
    meetsExactGeometry: z.boolean().optional(),
    requiresReview: z.boolean().optional(),
    orderedArcErrorP95: z.number().nonnegative().nullable().optional(),
    orderedArcHausdorff: z.number().nonnegative().nullable().optional(),
    anchorCount: z.number().int().nonnegative(),
    lowConfidenceRegions: z.array(z.object({
      x: z.number(), y: z.number(), width: z.number(), height: z.number()
    })),
    warnings: z.array(z.string())
  }),
  metadata: z.object({
    model: z.string(),
    offsetPx: z.number(),
    sourceHash: z.string().optional(),
    accuracy: z.enum(["fast", "balanced", "maximum"]).optional(),
    pathProfile: z.enum(["compact", "jp-client-exact"]).optional(),
    analysisScale: z.number().positive().optional(),
    segmentationConfidence: z.number().min(0).max(1).nullable().optional()
  })
});

export interface JobStatus {
  id: string;
  status: "queued" | "segmenting" | "ready" | "vectorizing" | "completed" | "failed";
  progress: number;
  message: string;
  maskPreview?: string;
  result?: AutoPathResult;
  error?: string;
}
