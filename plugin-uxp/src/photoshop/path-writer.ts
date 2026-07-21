import type { AutoPathResult, ShapeOperation, VectorPath } from "../contracts";
import { withDocumentHistory } from "./history";

function mapOperation(operation: ShapeOperation, constants: any): unknown {
  const values: Record<ShapeOperation, unknown> = {
    add: constants.ShapeOperation.SHAPEADD,
    subtract: constants.ShapeOperation.SHAPESUBTRACT,
    intersect: constants.ShapeOperation.SHAPEINTERSECT,
    xor: constants.ShapeOperation.SHAPEXOR
  };
  return values[operation];
}

function makeSubPath(path: VectorPath, app: any, constants: any, pixelToPoint: number): any {
  const coordinate = (pair: [number, number]): [number, number] => [
    Number(pair[0]) * pixelToPoint,
    Number(pair[1]) * pixelToPoint
  ];
  const subPath = new app.SubPathInfo();
  subPath.closed = path.closed;
  subPath.operation = mapOperation(path.operation, constants);
  subPath.entireSubPath = path.points.map((sourcePoint) => {
    const point = new app.PathPointInfo();
    point.anchor = coordinate(sourcePoint.anchor);
    point.leftDirection = coordinate(sourcePoint.left);
    point.rightDirection = coordinate(sourcePoint.right);
    point.kind = sourcePoint.kind === "corner"
      ? constants.PointKind.CORNERPOINT
      : constants.PointKind.SMOOTHPOINT;
    return point;
  });
  return subPath;
}

async function removeIfPresent(document: any, name: string): Promise<void> {
  try {
    const existing = document.pathItems.getByName(name);
    await existing.remove();
  } catch (_notFound) {
    // Path names are unique enough for this plugin; a missing prior result is normal.
  }
}

/** Creates a single compound native PathItem that remains editable with Pen Tool. */
export async function writeNativePath(result: AutoPathResult, name = "AUTO_MAIN"): Promise<void> {
  const { app, constants } = require("photoshop");
  if (!result.paths.length) throw new Error("Engine returned no vector paths.");

  await withDocumentHistory("AI Auto Path: Create Path", async (document) => {
    await removeIfPresent(document, name);
    // PathPointInfo uses PostScript points even when document.width/height and
    // the engine contract are pixels. Explicit conversion keeps 72/300/600
    // ppi documents aligned identically.
    const resolution = Number(document.resolution) || 72;
    const pixelToPoint = 72 / resolution;
    const subPaths = result.paths.map((path) => makeSubPath(path, app, constants, pixelToPoint));
    const pathItem = document.pathItems.add(name, subPaths);
    await pathItem.select();
  });
}

export async function createClippingPath(name = "AUTO_MAIN", flatness = 0.2): Promise<void> {
  await withDocumentHistory("AI Auto Path: Set Clipping Path", async (document) => {
    const pathItem = document.pathItems.getByName(name);
    await pathItem.makeClippingPath(flatness);
  });
}
