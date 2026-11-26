import { useCallback, useState } from "react";
import { zip } from "../lib/zip";

// fetches a few files, zips them in the browser and hands the zip over as a download; busy meanwhile
export function useZipDownload() {
  const [busy, setBusy] = useState(false);
  const download = useCallback(async (name: string, files: { name: string; url: string }[]) => {
    setBusy(true);
    try {
      const data = await Promise.all(
        files.map(async (f) => ({ name: f.name, data: new Uint8Array(await (await fetch(f.url)).arrayBuffer()) })),
      );
      const url = URL.createObjectURL(new Blob([zip(data)], { type: "application/zip" }));
      Object.assign(document.createElement("a"), { href: url, download: name }).click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } finally {
      setBusy(false);
    }
  }, []);
  return { busy, download };
}
