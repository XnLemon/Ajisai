import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Loader2, Minus, Plus } from "lucide-react";
import * as pdfjsLib from "pdfjs-dist";
import workerSrc from "pdfjs-dist/build/pdf.worker.min.mjs?url";

pdfjsLib.GlobalWorkerOptions.workerSrc = workerSrc;

interface PdfCanvasViewerProps {
  url: string;
  page: number;
  onPageChange: (page: number) => void;
  onNumPagesChange?: (n: number) => void;
}

export function PdfCanvasViewer({
  url,
  page,
  onPageChange,
  onNumPagesChange,
}: PdfCanvasViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pdfDocRef = useRef<pdfjsLib.PDFDocumentProxy | null>(null);

  const [numPages, setNumPages] = useState(0);
  const [zoom, setZoom] = useState(1.0);
  const [containerWidth, setContainerWidth] = useState(500);
  const [loading, setLoading] = useState(true);
  const [rendering, setRendering] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [docVersion, setDocVersion] = useState(0);

  // Track container width for crisp responsive scaling
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const measure = () => {
      const next = Math.max(260, el.clientWidth - 32);
      setContainerWidth(next);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Load PDF document
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    setNumPages(0);

    const loadingTask = pdfjsLib.getDocument({ url });

    loadingTask.promise
      .then((doc) => {
        if (cancelled) {
          return;
        }
        pdfDocRef.current = doc;
        setNumPages(doc.numPages);
        onNumPagesChange?.(doc.numPages);
        setDocVersion((v) => v + 1);
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "PDF 加载失败");
        setLoading(false);
      });

    return () => {
      cancelled = true;
      pdfDocRef.current = null;
      void loadingTask.destroy();
    };
  }, [url]);

  // Render active page to HiDPI canvas
  useEffect(() => {
    const doc = pdfDocRef.current;
    const canvas = canvasRef.current;
    if (!doc || !canvas || numPages === 0) return;

    const targetPage = Math.min(Math.max(page, 1), numPages);
    let cancelled = false;
    let renderTask: pdfjsLib.RenderTask | null = null;
    setRendering(true);

    doc
      .getPage(targetPage)
      .then((pdfPage) => {
        if (cancelled) return;
        const baseViewport = pdfPage.getViewport({ scale: 1 });
        const fitScale = (containerWidth / baseViewport.width) * zoom;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const viewport = pdfPage.getViewport({ scale: fitScale });

        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;

        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#FFFFFF";
        ctx.fillRect(0, 0, viewport.width, viewport.height);

        renderTask = pdfPage.render({
          canvas,
          canvasContext: ctx,
          viewport,
        });
        return renderTask.promise;
      })
      .then(() => {
        if (!cancelled) setRendering(false);
      })
      .catch((err) => {
        if (cancelled) return;
        if (err && typeof err === "object" && "name" in err && err.name === "RenderingCancelledException") {
          return;
        }
        setError(err instanceof Error ? err.message : "页面渲染失败");
        setRendering(false);
      });

    return () => {
      cancelled = true;
      renderTask?.cancel();
    };
  }, [docVersion, numPages, page, zoom, containerWidth]);

  const safePage = numPages > 0 ? Math.min(Math.max(page, 1), numPages) : page;

  return (
    <div className="flex h-full min-h-0 flex-col bg-[#F3F0E9]">
      {/* Scrollable canvas stage */}
      <div ref={containerRef} className="flex-1 overflow-auto p-4">
        {loading && (
          <div className="flex h-full items-center justify-center gap-2 text-[12.5px] text-[#57534E]">
            <Loader2 className="h-4 w-4 animate-spin text-[#8A837A]" />
            <span>正在加载 PDF...</span>
          </div>
        )}

        {!loading && error && (
          <div className="mx-auto mt-10 max-w-sm rounded-xl border border-[#E7E2D8] bg-white p-4 text-center text-[12.5px] text-[#B4532A]">
            <div className="font-medium text-[#1C1917]">无法内嵌预览此 PDF</div>
            <p className="mt-1 text-[12px] text-[#57534E]">{error}</p>
            <p className="mt-1.5 text-[11.5px] text-[#8A837A]">可点击右上角「外部打开」查看原文件</p>
          </div>
        )}

        <div className={`flex justify-center ${loading || error ? "hidden" : ""}`}>
          <canvas
            ref={canvasRef}
            className="surface-raised block rounded-sm bg-white"
          />
        </div>
      </div>

      {/* Minimal Sunbeam bottom control strip */}
      <div className="flex items-center justify-between border-t border-[#E7E2D8] bg-white px-4 py-2 text-[12px] text-[#57534E]">
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={safePage <= 1 || numPages === 0}
            onClick={() => onPageChange(Math.max(1, safePage - 1))}
            className="rounded-md p-1 transition hover:bg-[#F3F0E9] hover:text-[#1C1917] disabled:opacity-35"
            aria-label="上一页"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <span className="font-mono-meta min-w-[56px] text-center text-[11.5px] text-[#1C1917]">
            {numPages > 0 ? `${safePage} / ${numPages}` : "—"}
          </span>
          <button
            type="button"
            disabled={numPages === 0 || safePage >= numPages}
            onClick={() => onPageChange(Math.min(numPages, safePage + 1))}
            className="rounded-md p-1 transition hover:bg-[#F3F0E9] hover:text-[#1C1917] disabled:opacity-35"
            aria-label="下一页"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
          {rendering && <Loader2 className="ml-1 h-3 w-3 animate-spin text-[#8A837A]" />}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={zoom <= 0.75}
            onClick={() => setZoom((z) => Math.max(0.75, Math.round((z - 0.15) * 100) / 100))}
            className="rounded-md p-1 transition hover:bg-[#F3F0E9] hover:text-[#1C1917] disabled:opacity-35"
            aria-label="缩小"
          >
            <Minus className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1.0)}
            className="font-mono-meta min-w-[44px] rounded px-1 py-0.5 text-center text-[11px] text-[#57534E] hover:bg-[#F3F0E9] hover:text-[#1C1917]"
            title="重置缩放"
          >
            {Math.round(zoom * 100)}%
          </button>
          <button
            type="button"
            disabled={zoom >= 2.0}
            onClick={() => setZoom((z) => Math.min(2.0, Math.round((z + 0.15) * 100) / 100))}
            className="rounded-md p-1 transition hover:bg-[#F3F0E9] hover:text-[#1C1917] disabled:opacity-35"
            aria-label="放大"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
