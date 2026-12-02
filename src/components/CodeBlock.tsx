import { useState } from 'react';
import { Check, Copy } from 'lucide-react';

interface CodeBlockProps {
  code: string;
  language?: string;
  filename?: string;
  compact?: boolean;
}

export function CodeBlock({
  code,
  language = 'rust',
  filename,
  compact = false,
}: CodeBlockProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
    } catch {
      // Clipboard API fallback ignored in restricted frames
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="overflow-hidden rounded-lg border border-white/12 bg-[#0A0C11] text-[#E5E7EB] shadow-sm">
      <div className="flex items-center justify-between gap-3 border-b border-white/10 bg-[#10131B] px-3.5 py-2 text-xs">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="inline-flex items-center gap-1.5" aria-hidden="true">
            <span className="h-2 w-2 rounded-full bg-[#E85D2A]/80" />
            <span className="h-2 w-2 rounded-full bg-[#D6A74F]/70" />
            <span className="h-2 w-2 rounded-full bg-[#2DD4BF]/70" />
          </span>
          {filename ? (
            <span className="truncate font-mono text-[11px] font-medium text-[#D1D5DB]">
              {filename}
            </span>
          ) : (
            <span className="font-mono text-[11px] uppercase tracking-wider text-[#9CA3AF]">
              {language}
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={handleCopy}
          aria-label="Copy code snippet"
          className="inline-flex items-center gap-1.5 rounded px-2 py-1 font-mono text-[11px] font-medium text-[#9CA3AF] hover:bg-white/8 hover:text-[#F3F4F6] transition-colors cursor-pointer"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
              <span className="text-[#2DD4BF]">Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>

      <pre
        className={`overflow-x-auto font-mono leading-relaxed text-[#E5E7EB] ${
          compact ? 'p-3.5 text-xs' : 'p-4 text-[13px]'
        }`}
      >
        <code>{code}</code>
      </pre>
    </div>
  );
}
