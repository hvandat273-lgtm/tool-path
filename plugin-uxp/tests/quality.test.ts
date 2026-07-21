import { describe, expect, it } from "vitest";
import { autoPathResultSchema, type AutoPathResult } from "../src/contracts";
import { formatQualitySummary } from "../src/ui/quality";

function resultWithQuality(quality: AutoPathResult["quality"]): AutoPathResult {
  return {
    width: 10,
    height: 10,
    paths: [{
      name: "AUTO_MAIN",
      closed: true,
      operation: "add",
      points: [
        { anchor: [0, 0], left: [0, 0], right: [0, 0], kind: "corner" },
        { anchor: [9, 0], left: [9, 0], right: [9, 0], kind: "corner" },
        { anchor: [0, 9], left: [0, 9], right: [0, 9], kind: "corner" }
      ]
    }],
    quality,
    metadata: { model: "test-model", offsetPx: 0 }
  };
}

describe("quality report compatibility", () => {
  it("accepts and renders a legacy P95-only report", () => {
    const result = resultWithQuality({
      qualityScore: 90,
      boundaryErrorP95: 0.4,
      anchorCount: 3,
      lowConfidenceRegions: [],
      warnings: []
    });

    expect(autoPathResultSchema.parse(result)).toEqual(result);
    expect(formatQualitySummary(result)).toBe(
      "Quality 90.0 · 3 anchors · P95 0.40 px · test-model."
    );
  });

  it("renders extended boundary and topology QA fields", () => {
    const result = resultWithQuality({
      qualityScore: 97.5,
      boundaryErrorP95: 0.21,
      boundaryErrorP99: 0.35,
      boundaryHausdorff: 0.72,
      topologyMatch: false,
      anchorCount: 42,
      lowConfidenceRegions: [],
      warnings: ["Review topology"]
    });

    expect(autoPathResultSchema.parse(result)).toEqual(result);
    expect(formatQualitySummary(result)).toContain(
      "P99 0.35 px · Hausdorff 0.72 px · Topology mismatch"
    );
    expect(formatQualitySummary(result)).toContain("Warnings: Review topology");
  });
});
