import { ArrowUpRight } from 'lucide-react';

export function Footer() {
  return (
    <footer className="border-t border-white/[0.08] bg-[#09090B] py-12">
      <div className="mx-auto flex max-w-[1360px] flex-col gap-6 px-6 sm:flex-row sm:items-center sm:justify-between lg:px-10">
        <div>
          <span className="font-display text-lg font-bold tracking-tight text-[#F4F4F6]">
            Monorok
          </span>
          <p className="mt-1 text-xs text-[#9CA3AF]">
            Deterministic Safe Rust desktop game engine · DirectX 12 · Vulkan · Metal
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-6 text-xs text-[#9CA3AF]">
          <a href="#renderer" className="hover:text-[#F4F4F6] transition-colors">
            Renderer
          </a>
          <a href="#runtime" className="hover:text-[#F4F4F6] transition-colors">
            ECS, Scene &amp; Input
          </a>
          <a href="#physics" className="hover:text-[#F4F4F6] transition-colors">
            Jolt Physics
          </a>
          <a href="#audio" className="hover:text-[#F4F4F6] transition-colors">
            Spatial Audio
          </a>
          <a href="#workspace" className="hover:text-[#F4F4F6] transition-colors">
            Workspace
          </a>
          <a
            href="https://github.com/OctoKeights/Monorok"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 text-[#D1D5DB] hover:text-[#F4F4F6] transition-colors"
          >
            <span>OctoKeights/Monorok</span>
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
        </div>
      </div>
    </footer>
  );
}
