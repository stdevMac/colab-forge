import { memo, useEffect, useRef } from "react";
import { isSafeOutputUrl } from "../../api";
import { XIcon } from "../Icons";
import type { GalleryItem } from "./ModelCatalog";

interface MediaLightboxProps {
  item: GalleryItem | null;
  onClose: () => void;
  copiedKey: string | null;
  onCopy: (key: string, value: string) => void;
}

export const MediaLightbox = memo(function MediaLightbox({
  item,
  onClose,
  copiedKey,
  onCopy,
}: MediaLightboxProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!item) return;
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    const frame = window.requestAnimationFrame(() => {
      closeBtnRef.current?.focus();
    });
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("keydown", onKeyDown);
      previousFocusRef.current?.focus?.();
    };
  }, [item, onClose]);

  if (!item) return null;
  const safeSrc = isSafeOutputUrl(item.src, { allowDataImage: true, allowBlob: true })
    ? item.src
    : "";

  return (
    <div
      className="modal-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      onKeyDown={(e) => {
        if (e.key === "Escape") onClose();
      }}
    >
      <dialog open className="lightbox-dialog" aria-modal="true" aria-label="Image preview">
        <div className="lightbox-head">
          <strong className="mono-ellipsis">{item.prompt}</strong>
          <button
            ref={closeBtnRef}
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close preview"
          >
            <XIcon size={16} />
          </button>
        </div>
        {safeSrc && <img src={safeSrc} alt={item.prompt} className="lightbox-img" />}
        {item.localPath && (
          <div className="lightbox-foot">
            <code className="mono-ellipsis">{item.localPath}</code>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onCopy("lb-path", item.localPath ?? "")}
            >
              {copiedKey === "lb-path" ? "Copied!" : "Copy Local Path"}
            </button>
          </div>
        )}
      </dialog>
    </div>
  );
});
