import { useState } from 'react';
import { ArrowUpRight, Layers } from 'lucide-react';
import { computeSafetyMetrics } from '../engine/workspaceGenerator';

import heroRenderUrl from '../assets/images/showcase_monolith_twilight.png';

const HERO_IMAGE_PATH = heroRenderUrl;

interface HeroSectionProps {
  onExploreArchitecture: () => void;
}

export function HeroSection({ onExploreArchitecture }: HeroSectionProps) {
  const [imgFailed, setImgFailed] = useState(false);
  const safety = computeSafetyMetrics();

  return (
    <section id="overview" className="border-b border-white/[0.08]">
      <div className="mx-auto max-w-[1360px] px-6 pt-12 pb-16 lg:px-10 lg:pt-16 lg:pb-20">
        {/* Top split: Editorial Thesis + Focal 16:9 renderer Render Showcase */}
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-stretch lg:gap-12">
          <div className="flex flex-col justify-between lg:col-span-5">
            <div>
              <p className="text-sm font-medium text-[#9CA3AF]">
                Desktop Rust Game Engine <span aria-hidden="true">·</span> DirectX 12 / Vulkan / Metal
              </p>

              <h1
                className="mt-5 font-display font-bold tracking-tight text-[#F4F4F6] leading-[1.06]"
                style={{ fontSize: 'clamp(2.35rem, 4vw, 3.65rem)' }}
              >
                Deterministic Safe Rust for renderer Desktop Games.
              </h1>

              <p className="mt-6 max-w-[54ch] text-base leading-relaxed text-[#B4BAC6]">
                Monorok eliminates third-party engine and middleware lock-in across your desktop
                titles. It pairs a high-efficiency multi-API renderer with a clean-room Rust port
                of Jolt Physics and an in-house spatial audio engine—confining{' '}
                <code className="text-[0.9em] text-[#F4F4F6]">unsafe</code> strictly to low-level
                hardware boundaries.
              </p>
            </div>

            <div className="mt-8 flex flex-wrap items-center gap-5 pt-2">
              <button
                type="button"
                onClick={onExploreArchitecture}
                className="inline-flex items-center justify-center rounded-md bg-[#E85D2A] px-5 py-2.5 text-sm font-semibold text-[#09090B] hover:bg-[#F26C3B] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F4F4F6]"
              >
                Inspect Renderer Pipeline
              </button>

              <a
                href="https://github.com/OctoKeights/Monorok"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 text-sm font-medium text-[#D1D5DB] hover:text-[#F4F4F6] transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#E85D2A]"
              >
                <span>github.com/OctoKeights/Monorok</span>
                <ArrowUpRight className="h-4 w-4 text-[#9CA3AF]" aria-hidden="true" />
              </a>
            </div>
          </div>

          {/* Dominant Focal Visual Carrier */}
          <div className="lg:col-span-7">
            <div className="relative h-full min-h-[280px] lg:min-h-[420px] overflow-hidden rounded-lg border border-white/[0.1] bg-[#111216]">
              {!imgFailed ? (
                <img
                  src={HERO_IMAGE_PATH}
                  alt="Monorok renderer real-time render target showing carved volcanic basalt monoliths, volumetric twilight rays, and wet puddle reflections"
                  referrerPolicy="no-referrer"
                  onError={() => setImgFailed(true)}
                  className="h-full w-full object-cover"
                />
              ) : (
                <div className="flex h-full min-h-[320px] flex-col items-center justify-center bg-gradient-to-br from-[#17191F] via-[#111216] to-[#09090B] p-8 text-center">
                  <Layers className="h-10 w-10 text-[#E85D2A]" aria-hidden="true" />
                  <p className="mt-3 font-display text-lg font-semibold text-[#F4F4F6]">
                    Monorok Visibility-Buffer Reference Frame
                  </p>
                  <p className="mt-1 text-sm text-[#9CA3AF]">
                    DirectX 12 · Vulkan 1.3 · Apple Metal 3
                  </p>
                </div>
              )}

              {/* Measured bottom contrast scrim for scene caption */}
              <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 via-black/45 to-transparent px-6 pt-14 pb-5">
                <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs text-[#D1D5DB]">
                  <span className="font-medium text-[#F4F4F6]">
                    Target Visual Benchmark — Visibility Buffer + Hardware RTGI
                  </span>
                  <span className="font-mono tabular-nums text-[#9CA3AF]">
                    2560×1440 · 7.91 ms GPU · AgX Filmic
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Full-width 4-column architectural facts strip beneath hero split */}
        <div className="mt-12 grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-white/[0.08] bg-white/[0.08] sm:grid-cols-2 lg:grid-cols-4">
          <div className="bg-[#111216] px-6 py-5">
            <p className="text-xs text-[#9CA3AF]">Graphics Abstraction</p>
            <p className="mt-1.5 font-display text-2xl font-bold text-[#F4F4F6] tabular-nums">
              3 Native APIs
            </p>
            <p className="mt-1 text-xs text-[#9CA3AF]">
              DirectX 12 · Vulkan 1.3 · Metal 3
            </p>
          </div>

          <div className="bg-[#111216] px-6 py-5">
            <p className="text-xs text-[#9CA3AF]">Memory Safety Boundary</p>
            <p className="mt-1.5 font-display text-2xl font-bold text-[#F4F4F6] tabular-nums">
              {safety.safeCodePct}% Safe Rust
            </p>
            <p className="mt-1 text-xs text-[#9CA3AF]">
              {safety.safeCrates} forbidden-unsafe crates · {safety.halCrates} audited HALs
            </p>
          </div>

          <div className="bg-[#111216] px-6 py-5">
            <p className="text-xs text-[#9CA3AF]">Deterministic Physics</p>
            <p className="mt-1.5 font-display text-2xl font-bold text-[#F4F4F6]">
              Jolt in Rust
            </p>
            <p className="mt-1 text-xs text-[#9CA3AF]">
              Bit-exact fixed step · Safe arena solver
            </p>
          </div>

          <div className="bg-[#111216] px-6 py-5">
            <p className="text-xs text-[#9CA3AF]">Audio Architecture</p>
            <p className="mt-1.5 font-display text-2xl font-bold text-[#F4F4F6]">
              Zero Middleware
            </p>
            <p className="mt-1 text-xs text-[#9CA3AF]">
              In-house DSP replacing FMOD &amp; Wwise
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
