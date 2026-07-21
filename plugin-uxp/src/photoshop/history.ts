type ModalContext = {
  isCancelled: boolean;
  hostControl: {
    suspendHistory(options: { documentID: number; name: string }): Promise<unknown>;
    resumeHistory(suspension: unknown, commit?: boolean): Promise<void>;
  };
};

/** Runs a short document write as one named Photoshop history state. */
export async function withDocumentHistory<T>(
  commandName: string,
  work: (document: any, context: ModalContext) => Promise<T>
): Promise<T> {
  const { app, core } = require("photoshop");
  let value: T | undefined;

  await core.executeAsModal(async (context: ModalContext) => {
    const document = app.activeDocument;
    if (!document) throw new Error("Open a Photoshop document first.");
    if (context.isCancelled) throw new Error("Photoshop command was cancelled.");

    const suspension = await context.hostControl.suspendHistory({
      documentID: document.id,
      name: commandName
    });
    try {
      value = await work(document, context);
      await context.hostControl.resumeHistory(suspension, true);
    } catch (error) {
      await context.hostControl.resumeHistory(suspension, false);
      throw error;
    }
  }, { commandName, timeOut: 5000 });

  return value as T;
}
