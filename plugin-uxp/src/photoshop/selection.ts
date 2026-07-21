import { withDocumentHistory } from "./history";

export async function makeSelectionFromPath(name = "AUTO_MAIN"): Promise<void> {
  const { constants } = require("photoshop");
  await withDocumentHistory("AI Auto Path: Make Selection", async (document) => {
    const pathItem = document.pathItems.getByName(name);
    await pathItem.makeSelection(0, true, constants.SelectionType.REPLACE);
  });
}
