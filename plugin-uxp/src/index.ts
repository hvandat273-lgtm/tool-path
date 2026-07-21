/** Photoshop 23.0 / UXP 5.5 bootstrap, matching Adobe's v4 panel sample. */

let mounted = false;

function renderBootstrapError(error: unknown): void {
  const target = document.querySelector("#auto-path-panel") as HTMLElement | null ?? document.body;
  const message = error instanceof Error ? error.message : String(error);
  target.innerHTML = `<div style="padding:12px;color:#ffb4b4;background:#2b2020;">AI Auto Path failed to start:<br>${message}</div>`;
}

function start(): boolean {
  if (mounted) return true;
  const target = document.querySelector("#auto-path-panel") as HTMLElement | null;
  if (!target) return false;
  try {
    const { mountPanel } = require("./ui/panel") as typeof import("./ui/panel");
    mountPanel(target);
    mounted = true;
    return true;
  } catch (error) {
    renderBootstrapError(error);
    return false;
  }
}

// UXP v4 normally parses the complete HTML document before evaluating scripts
// in <head>, as shown in Adobe's PS 22+ vanilla panel sample. Keep the standard
// DOM event fallback as well for hosts that evaluate scripts while parsing.
if (!start()) {
  document.addEventListener("DOMContentLoaded", start);
}
