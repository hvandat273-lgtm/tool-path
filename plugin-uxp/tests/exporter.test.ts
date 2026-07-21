import { describe, expect, it } from "vitest";
import { pathToSvgData, resultToSvg } from "../src/svg/exporter";
import type { AutoPathResult, VectorPath } from "../src/contracts";

const outer: VectorPath = {
  name: "AUTO_MAIN",
  closed: true,
  operation: "add",
  points: [
    { anchor: [0, 0], left: [0, 0], right: [0, 0], kind: "corner" },
    { anchor: [100, 0], left: [100, 0], right: [100, 0], kind: "corner" },
    { anchor: [100, 100], left: [100, 100], right: [100, 100], kind: "corner" },
    { anchor: [0, 100], left: [0, 100], right: [0, 100], kind: "corner" }
  ]
};

describe("SVG export", () => {
  it("uses cubic segments and closes a Photoshop path", () => {
    expect(pathToSvgData(outer)).toBe("M 0 0 C 0 0 100 0 100 0 C 100 0 100 100 100 100 C 100 100 0 100 0 100 C 0 100 0 0 0 0 Z");
  });

  it("uses document coordinates and evenodd fill for compound paths", () => {
    const result: AutoPathResult = {
      width: 100,
      height: 100,
      paths: [outer],
      quality: { qualityScore: 99, boundaryErrorP95: 0, anchorCount: 4, lowConfidenceRegions: [], warnings: [] },
      metadata: { model: "test", offsetPx: 0, sourceHash: "<safe>" }
    };
    const svg = resultToSvg(result);
    expect(svg).toContain('viewBox="0 0 100 100"');
    expect(svg).toContain('fill-rule="evenodd"');
    expect(svg).toContain("&lt;safe&gt;");
  });
});
