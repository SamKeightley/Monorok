import { useState } from 'react';
import { Menu, X } from 'lucide-react';

interface TopBarProps {
  onExportWorkspace: () => void;
}

const NAV_LINKS = [
  { href: '#renderer', label: 'Renderer' },
  { href: '#runtime', label: 'Runtime' },
  { href: '#physics', label: 'Physics' },
  { href: '#audio', label: 'Audio' },
  { href: '#workspace', label: 'Workspace' },
];

export function TopBar({ onExportWorkspace }: TopBarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="sticky top-0 z-40 border-b border-white/[0.08] bg-[#09090B]/92 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-[1360px] items-center justify-between gap-8 px-6 lg:px-10">
        {/* Zone 1: Single-element brand wordmark */}
        <a
          href="#overview"
          className="font-display text-xl font-bold tracking-tight text-[#F4F4F6] whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#E85D2A]"
        >
          Monorok
        </a>

        {/* Zone 2: Concise single-line navigation links */}
        <nav
          aria-label="Primary navigation"
          className="hidden md:flex items-center gap-7 text-sm font-medium text-[#9CA3AF]"
        >
          {NAV_LINKS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="py-1 text-[#9CA3AF] hover:text-[#F4F4F6] border-b border-transparent hover:border-white/30 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#E85D2A]"
            >
              {item.label}
            </a>
          ))}
        </nav>

        {/* Zone 3: Single primary action */}
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={onExportWorkspace}
            className="hidden sm:inline-flex items-center justify-center rounded-md bg-[#E85D2A] px-4 py-2 text-sm font-semibold text-[#09090B] hover:bg-[#F26C3B] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F4F4F6]"
          >
            Export Workspace
          </button>

          <button
            type="button"
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((prev) => !prev)}
            className="inline-flex md:hidden items-center justify-center rounded-md border border-white/15 p-2 text-[#F4F4F6] hover:bg-white/5 transition-colors cursor-pointer"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {/* Mobile navigation drawer */}
      {mobileOpen && (
        <nav
          aria-label="Mobile navigation"
          className="md:hidden border-t border-white/[0.08] bg-[#111216] px-6 py-4"
        >
          <div className="flex flex-col gap-3">
            {NAV_LINKS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className="py-2 text-sm font-medium text-[#D1D5DB] hover:text-[#F4F4F6]"
              >
                {item.label}
              </a>
            ))}
            <button
              type="button"
              onClick={() => {
                setMobileOpen(false);
                onExportWorkspace();
              }}
              className="mt-2 w-full rounded-md bg-[#E85D2A] px-4 py-2.5 text-sm font-semibold text-[#09090B] hover:bg-[#F26C3B] transition-colors cursor-pointer"
            >
              Export Workspace
            </button>
          </div>
        </nav>
      )}
    </header>
  );
}
