import type { AutoPathResult, PathPoint, VectorPath } from "../contracts";

function number(value: number): string {
  return Number(value.toFixed(3)).toString();
}

function point([x, y]: [number, number]): string {
  return `${number(x)} ${number(y)}`;
}

/** Serializes a closed Photoshop-compatible cubic path to SVG path data. */
export function pathToSvgData(path: VectorPath): string {
  if (!path.points.length) return "";
  const commands = [`M ${point(path.points[0].anchor)}`];
  for (let index = 0; index < path.points.length; index += 1) {
    const current: PathPoint = path.points[index];
    const next: PathPoint = path.points[(index + 1) % path.points.length];
    if (index === path.points.length - 1 && !path.closed) break;
    commands.push(`C ${point(current.right)} ${point(next.left)} ${point(next.anchor)}`);
  }
  if (path.closed) commands.push("Z");
  return commands.join(" ");
}

function escapeXml(value: string): string {
  return value.replace(/[<>&"']/g, (character) => ({
    "<": "&lt;", ">": "&gt;", "&": "&amp;", "\"": "&quot;", "'": "&apos;"
  })[character] ?? character);
}

export function resultToSvg(result: AutoPathResult): string {
  const metadata = escapeXml(JSON.stringify(result.metadata));
  const d = result.paths.map(pathToSvgData).filter(Boolean).join(" ");
  return [
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>",
    `<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"${number(result.width)}\" height=\"${number(result.height)}\" viewBox=\"0 0 ${number(result.width)} ${number(result.height)}\">`,
    `<metadata>${metadata}</metadata>`,
    `<path fill=\"#000\" fill-rule=\"evenodd\" d=\"${d}\"/>`,
    "</svg>"
  ].join("\n");
}

export async function saveText(suggestedName: string, contents: string): Promise<boolean> {
  const { storage } = require("uxp");
  const file = await storage.localFileSystem.getFileForSaving(suggestedName, {
    types: [suggestedName.endsWith(".svg") ? "svg" : "json"]
  });
  if (!file) return false;
  await file.write(contents, { format: storage.formats.utf8 });
  return true;
}
