import type { ImagePayload } from "../contracts";

export interface PreviewRead {
  payload: ImagePayload;
  documentId: number;
  rgba: Uint8ClampedArray;
}

function toBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000;
  let binary = "";
  for (let start = 0; start < bytes.length; start += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(start, start + chunkSize));
  }
  return btoa(binary);
}

function toRgba(bytes: Uint8Array, channels: 3 | 4): Uint8ClampedArray {
  if (channels === 4) return new Uint8ClampedArray(bytes);
  const rgba = new Uint8ClampedArray((bytes.length / 3) * 4);
  for (let input = 0, output = 0; input < bytes.length; input += 3, output += 4) {
    rgba[output] = bytes[input];
    rgba[output + 1] = bytes[input + 1];
    rgba[output + 2] = bytes[input + 2];
    rgba[output + 3] = 255;
  }
  return rgba;
}

/**
 * Reads an 8-bit composite preview. `sourceBounds` and `pyramidLevel` travel
 * with the pixel buffer so the engine can return original-document coordinates
 * even when Photoshop reads from a cached pyramid level.
 */
export async function readDocumentPreview(maxEdge = 1536): Promise<PreviewRead> {
  const { app, imaging } = require("photoshop");
  const document = app.activeDocument;
  if (!document) throw new Error("Open a Photoshop document first.");

  const originalWidth = Math.round(Number(document.width));
  const originalHeight = Math.round(Number(document.height));
  if (originalWidth < 1 || originalHeight < 1) {
    throw new Error("The active document has invalid pixel dimensions.");
  }

  const targetSize = originalWidth >= originalHeight
    ? { width: Math.min(maxEdge, originalWidth) }
    : { height: Math.min(maxEdge, originalHeight) };
  const pixelObject = await imaging.getPixels({
    documentID: document.id,
    sourceBounds: { left: 0, top: 0, width: originalWidth, height: originalHeight },
    targetSize,
    colorSpace: "RGB",
    componentSize: 8,
    applyAlpha: false
  });

  try {
    const imageData = pixelObject.imageData;
    const channels = imageData.components as number;
    if (channels !== 3 && channels !== 4) {
      throw new Error(`Expected RGB/RGBA preview; Photoshop returned ${channels} channels.`);
    }
    const bytes = await imageData.getData({ chunky: true }) as Uint8Array;
    const bounds = pixelObject.sourceBounds;
    return {
      documentId: document.id,
      rgba: toRgba(bytes, channels as 3 | 4),
      payload: {
        width: imageData.width,
        height: imageData.height,
        originalWidth,
        originalHeight,
        sourceBounds: {
          left: bounds.left,
          top: bounds.top,
          width: bounds.width ?? (bounds.right - bounds.left),
          height: bounds.height ?? (bounds.bottom - bounds.top)
        },
        pyramidLevel: pixelObject.level ?? 0,
        channels: channels as 3 | 4,
        componentSize: 8,
        encoding: "base64-raw-chunky",
        data: toBase64(bytes)
      }
    };
  } finally {
    pixelObject.imageData.dispose();
  }
}
