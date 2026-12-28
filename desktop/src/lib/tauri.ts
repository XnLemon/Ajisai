export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function pickLocalPaperFile(): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const { open } = await import("@tauri-apps/plugin-dialog");
  const selected = await open({
    multiple: false,
    filters: [
      {
        name: "论文草稿",
        extensions: ["pdf", "md", "markdown", "txt"],
      },
    ],
  });
  if (typeof selected === "string") {
    return selected;
  }
  return null;
}

export async function subscribeNativeFileDrop(
  onDrop: (paths: string[]) => void,
  onHover?: (hovering: boolean) => void,
): Promise<() => void> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  const { getCurrentWebview } = await import("@tauri-apps/api/webview");
  const unlisten = await getCurrentWebview().onDragDropEvent((event) => {
    if (event.payload.type === "enter" || event.payload.type === "over") {
      onHover?.(true);
    } else if (event.payload.type === "leave") {
      onHover?.(false);
    } else if (event.payload.type === "drop") {
      onHover?.(false);
      if (event.payload.paths.length > 0) {
        onDrop(event.payload.paths);
      }
    }
  });
  return unlisten;
}
