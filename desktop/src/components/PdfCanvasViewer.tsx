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
  highlightBbox?: number[] | null;
  highlightPage?: number | null;
}

export function PdfCanvasViewer({
  url,
  page,
  onPageChange,
  onNumPagesChange,
  highlightBbox = null,
  highlightPage = null,
}: PdfCanvasViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const highlightRef = useRef<HTMLDivElement | null>(null);
  const pdfDocRef = useRef<pdfjsLib.PDFDocumentProxy | null>(null);

  const [numPages, setNumPages] = useState(0);
  const [zoom, setZoom] = useState(1.0);
  const [containerWidth, setContainerWidth] = useState(500);
  const [pageSize, setPageSize] = useState<{ width: number; height: number } | null>(null);
  const [loading, setLoading] = useState(true);
  const [rendering, setRendering] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [docVersion, setDocVersion] = useState(0);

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
        setPageSize({ width: baseViewport.width, height: baseViewport.height });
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

  const validHighlightStyle = (() => {
    if (
      !pageSize ||
      !highlightBbox ||
      highlightBbox.length !== 4 ||
      (highlightPage !== null && highlightPage !== undefined && safePage !== highlightPage)
    ) {
      return null;
    }
    const [x0, y0, x1, y1] = highlightBbox;
    if (
      !Number.isFinite(x0) ||
      !Number.isFinite(y0) ||
      !Number.isFinite(x1) ||
      !Number.isFinite(y1) ||
      x1 <= x0 ||
      y1 <= y0
    ) {
      return null;
    }
    const padX = 4;
    const padY = 3;
    const cx0 = Math.max(0, x0 - padX);
    const cy0 = Math.max(0, y0 - padY);
    const cx1 = Math.min(pageSize.width, x1 + padX);
    const cy1 = Math.min(pageSize.height, y1 + padY);
    return {
      left: `${(cx0 / pageSize.width) * 100}%`,
      top: `${(cy0 / pageSize.height) * 100}%`,
      width: `${((cx1 - cx0) / pageSize.width) * 100}%`,
      height: `${((cy1 - cy0) / pageSize.height) * 100}%`,
    };
  })();

  useEffect(() => {
    if (!rendering && validHighlightStyle && highlightRef.current) {
      highlightRef.current.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [rendering, safePage, highlightPage, highlightBbox?.join(",")]);

  return (
    <div className="flex h-full min-h-0 flex-col bg-chrome">
      <div ref={containerRef} className="flex-1 overflow-auto p-4">
        {loading && (
          <div className="flex h-full items-center justify-center gap-2 text-[12.5px] text-ink-2">
            <Loader2 className="h-4 w-4 animate-spin text-ink-3" />
            <span>正在加载 PDF...</span>
          </div>
        )}

        {!loading && error && (
          <div className="mx-auto mt-10 max-w-sm rounded-xl border border-hairline bg-raised p-4 text-center text-[12.5px] text-rust">
            <div className="font-medium text-ink">无法内嵌预览此 PDF</div>
            <p className="mt-1 text-[12px] text-ink-2">{error}</p>
            <p className="mt-1.5 text-[11.5px] text-ink-3">可点击右上角「外部打开」查看原文件</p>
          </div>
        )}

        <div className={`flex justify-center ${loading || error ? "hidden" : ""}`}>
          {/* Keep authentic white paper sheet for PDF legibility even in dark mode */}
          <div className="relative inline-block">
            <canvas
              ref={canvasRef}
              className="block rounded-sm border border-hairline bg-white shadow-[0_6px_20px_rgba(0,0,0,0.16)]"
            />
            {validHighlightStyle && (
              <div
                ref={highlightRef}
                aria-label="引用高亮区域"
                className="pointer-events-none absolute rounded-[3px] bg-sunbeam/22 ring-2 ring-sunbeam/85 transition-opacity"
                style={validHighlightStyle}
              />
            )}
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between border-t border-hairline bg-raised px-4 py-2 text-[12px] text-ink-2">
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={safePage <= 1 || numPages === 0}
            onClick={() => onPageChange(Math.max(1, safePage - 1))}
            className="rounded-md p-1 transition hover:bg-chrome hover:text-ink disabled:opacity-35"
            aria-label="上一页"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <span className="font-mono-meta min-w-[56px] text-center text-[11.5px] text-ink">
            {numPages > 0 ? `${safePage} / ${numPages}` : "—"}
          </span>
          <button
            type="button"
            disabled={numPages === 0 || safePage >= numPages}
            onClick={() => onPageChange(Math.min(numPages, safePage + 1))}
            className="rounded-md p-1 transition hover:bg-chrome hover:text-ink disabled:opacity-35"
            aria-label="下一页"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
          {rendering && <Loader2 className="ml-1 h-3 w-3 animate-spin text-ink-3" />}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={zoom <= 0.75}
            onClick={() => setZoom((z) => Math.max(0.75, Math.round((z - 0.15) * 100) / 100))}
            className="rounded-md p-1 transition hover:bg-chrome hover:text-ink disabled:opacity-35"
            aria-label="缩小"
          >
            <Minus className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1.0)}
            className="font-mono-meta min-w-[44px] rounded px-1 py-0.5 text-center text-[11px] text-ink-2 hover:bg-chrome hover:text-ink"
            title="重置缩放"
          >
            {Math.round(zoom * 100)}%
          </button>
          <button
            type="button"
            disabled={zoom >= 2.0}
            onClick={() => setZoom((z) => Math.min(2.0, Math.round((z + 0.15) * 100) / 100))}
            className="rounded-md p-1 transition hover:bg-chrome hover:text-ink disabled:opacity-35"
            aria-label="放大"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
