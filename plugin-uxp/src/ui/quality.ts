import type { AutoPathResult } from "../contracts";

function metric(value: number): string {
  return `${value.toFixed(2)} px`;
}

/** Format legacy P95-only and extended maximum-quality reports. */
export function formatQualitySummary(
  result: Pick<AutoPathResult, "quality" | "metadata">
): string {
  const quality = result.quality;
  const parts = [
    `Quality ${quality.qualityScore.toFixed(1)}`,
    `${quality.anchorCount} anchors`,
    `P95 ${metric(quality.boundaryErrorP95)}`
  ];

  if (typeof quality.boundaryErrorP99 === "number") {
    parts.push(`P99 ${metric(quality.boundaryErrorP99)}`);
  }
  if (typeof quality.boundaryHausdorff === "number") {
    parts.push(`Hausdorff ${metric(quality.boundaryHausdorff)}`);
  }
  if (typeof quality.topologyMatch === "boolean") {
    parts.push(quality.topologyMatch ? "Topology OK" : "Topology mismatch");
  }

  parts.push(result.metadata.model);
  if (result.metadata.analysisScale) {
    parts.push(`scale ${result.metadata.analysisScale.toFixed(2)}x`);
  }
  if (quality.lowConfidenceRegions.length) {
    parts.push(`review ${quality.lowConfidenceRegions.length} area(s)`);
  }

  const warnings = quality.warnings.length
    ? ` Warnings: ${quality.warnings.join("; ")}`
    : "";
  return `${parts.join(" · ")}.${warnings}`;
}
