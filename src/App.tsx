/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { TopBar } from './components/TopBar';
import { HeroSection } from './components/HeroSection';
import { RendererSection } from './components/RendererSection';
import { CoreRuntimeSection } from './components/CoreRuntimeSection';
import { PhysicsSection } from './components/PhysicsSection';
import { AudioSection } from './components/AudioSection';
import { WorkspaceSection } from './components/WorkspaceSection';
import { Footer } from './components/Footer';

export default function App() {
  const scrollToSection = (id: string) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  return (
    <div className="min-h-screen bg-[#09090B] text-[#F4F4F6]">
      <TopBar onExportWorkspace={() => scrollToSection('workspace')} />
      <main>
        <HeroSection onExploreArchitecture={() => scrollToSection('renderer')} />
        <RendererSection />
        <CoreRuntimeSection />
        <PhysicsSection />
        <AudioSection />
        <WorkspaceSection />
      </main>
      <Footer />
    </div>
  );
}
