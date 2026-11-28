import { memo, useEffect, useRef, useState } from "react";
import { CheckIcon, CopyIcon } from "./Icons";

type ListEntry = { id: string; text: string };

type Block =
  | { id: string; type: "code"; lang: string; content: string }
  | { id: string; type: "ul"; items: ListEntry[] }
  | { id: string; type: "ol"; items: ListEntry[] }
  | { id: string; type: "p"; text: string };

function parseMarkdownBlocks(source: string): Block[] {
  const blocks: Block[] = [];
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  let i = 0;
  let seq = 0;

  while (i < lines.length) {
    const line = lines[i] ?? "";

    // Fenced code block
    const fenceMatch = line.match(/^```([\w.+-]*)\s*$/);
    if (fenceMatch) {
      const lang = fenceMatch[1] ?? "";
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i] ?? "")) {
        codeLines.push(lines[i] ?? "");
        i++;
      }
      if (i < lines.length) i++; // consume closing fence
      blocks.push({ id: `code-${++seq}`, type: "code", lang, content: codeLines.join("\n") });
      continue;
    }

    // Blank line
    if (!line.trim()) {
      i++;
      continue;
    }

    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items: ListEntry[] = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i] ?? "")) {
        items.push({ id: `li-${++seq}`, text: (lines[i] ?? "").replace(/^\s*[-*+]\s+/, "") });
        i++;
      }
      blocks.push({ id: `ul-${++seq}`, type: "ul", items });
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: ListEntry[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i] ?? "")) {
        items.push({ id: `li-${++seq}`, text: (lines[i] ?? "").replace(/^\s*\d+\.\s+/, "") });
        i++;
      }
      blocks.push({ id: `ol-${++seq}`, type: "ol", items });
      continue;
    }

    // Paragraph (collect consecutive non-empty, non-list, non-fence lines)
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      (lines[i] ?? "").trim().length > 0 &&
      !/^```/.test(lines[i] ?? "") &&
      !/^\s*[-*+]\s+/.test(lines[i] ?? "") &&
      !/^\s*\d+\.\s+/.test(lines[i] ?? "")
    ) {
      paraLines.push(lines[i] ?? "");
      i++;
    }
    if (paraLines.length > 0) {
      blocks.push({ id: `p-${++seq}`, type: "p", text: paraLines.join("\n") });
    }
  }

  return blocks;
}

/** Render inline markdown (`code`, **bold**, *italic*) strictly as React nodes (zero innerHTML). */
function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const tokenRe = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*)/g;
  let lastIndex = 0;
  let keyIdx = 0;

  for (const match of text.matchAll(tokenRe)) {
    const matchIdx = match.index ?? 0;
    if (matchIdx > lastIndex) {
      nodes.push(text.slice(lastIndex, matchIdx));
    }
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={`ic-${keyIdx++}`} className="md-inline-code">
          {token.slice(1, -1)}
        </code>,
      );
    } else if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(<strong key={`b-${keyIdx++}`}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      nodes.push(<em key={`em-${keyIdx++}`}>{token.slice(1, -1)}</em>);
    }
    lastIndex = matchIdx + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

function CodeFenceBlock({ lang, content }: { lang: string; content: string }) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable
    }
  }

  return (
    <div className="md-code-block">
      <div className="md-code-head">
        <span className="md-code-lang">{lang || "code"}</span>
        <button
          type="button"
          className="md-code-copy"
          onClick={() => void handleCopy()}
          aria-label="Copy code block"
        >
          {copied ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      </div>
      <pre>
        <code>{content}</code>
      </pre>
    </div>
  );
}

/** Pure-React lightweight Markdown renderer for LLM Chat responses (zero dangerouslySetInnerHTML). */
export const MarkdownText = memo(function MarkdownText({ text }: { text: string }) {
  const blocks = parseMarkdownBlocks(text);
  if (blocks.length === 0) return null;

  return (
    <div className="md-body">
      {blocks.map((block) => {
        if (block.type === "code") {
          return <CodeFenceBlock key={block.id} lang={block.lang} content={block.content} />;
        }
        if (block.type === "ul") {
          return (
            <ul key={block.id} className="md-list">
              {block.items.map((item) => (
                <li key={item.id}>{renderInline(item.text)}</li>
              ))}
            </ul>
          );
        }
        if (block.type === "ol") {
          return (
            <ol key={block.id} className="md-list">
              {block.items.map((item) => (
                <li key={item.id}>{renderInline(item.text)}</li>
              ))}
            </ol>
          );
        }
        return (
          <p key={block.id} className="md-para">
            {renderInline(block.text)}
          </p>
        );
      })}
    </div>
  );
});
