import { FormEvent, useMemo, useState } from 'react';
import { FolderTree, Plus, Trash2 } from 'lucide-react';
import {
  addSceneNode,
  computeResidentSceneMemoryMb,
  createInitialSceneManagerState,
  loadScene,
  nudgeNodeLocalPosition,
  removeSceneNode,
  reparentSceneNode,
  resolveSceneHierarchy,
  RUST_SCENE_MANAGER_CODE,
  SceneManagerState,
  SceneNodeKind,
  switchActiveScene,
  unloadScene,
} from '../engine/sceneManager';

export function ScenePanel() {
  const [state, setState] = useState<SceneManagerState>(() => createInitialSceneManagerState());
  const [selectedNodeId, setSelectedNodeId] = useState<string>('fm-ruins');
  const [sceneNotice, setSceneNotice] = useState<string | null>(null);

  // Add child object form
  const [newObjName, setNewObjName] = useState('');
  const [newObjKind, setNewObjKind] = useState<SceneNodeKind>('mesh');
  const [newObjError, setNewObjError] = useState<string | null>(null);

  const activeScene = useMemo(
    () => state.scenes.find((s) => s.id === state.activeSceneId) ?? state.scenes[0],
    [state],
  );

  const resolvedHierarchy = useMemo(
    () => resolveSceneHierarchy(activeScene.nodes),
    [activeScene.nodes],
  );

  const selectedNode =
    resolvedHierarchy.find((n) => n.id === selectedNodeId) ?? resolvedHierarchy[0];

  const residentMemoryMb = useMemo(() => computeResidentSceneMemoryMb(state), [state]);

  const handleLoad = (sceneId: string) => {
    setState((prev) => loadScene(prev, sceneId));
    setSceneNotice(null);
  };

  const handleSwitch = (sceneId: string) => {
    const next = switchActiveScene(state, sceneId);
    setState(next);
    const target = next.scenes.find((s) => s.id === sceneId);
    if (target && target.nodes[0]) {
      setSelectedNodeId(target.nodes[0].id);
    }
    setSceneNotice(null);
  };

  const handleUnload = (sceneId: string) => {
    const res = unloadScene(state, sceneId);
    if (res.error) {
      setSceneNotice(res.error);
      return;
    }
    setState(res.state);
    setSceneNotice(null);
  };

  const handleAddObject = (e: FormEvent) => {
    e.preventDefault();
    const res = addSceneNode(
      state,
      activeScene.id,
      selectedNode.id,
      newObjName,
      newObjKind,
      { x: 2, y: 1, z: -2 },
    );
    if (res.error) {
      setNewObjError(res.error);
      return;
    }
    setState(res.state);
    setNewObjName('');
    setNewObjError(null);
  };

  const handleReparent = (newParentId: string) => {
    const res = reparentSceneNode(state, activeScene.id, selectedNode.id, newParentId);
    if (res.error) {
      setSceneNotice(res.error);
      return;
    }
    setState(res.state);
    setSceneNotice(null);
  };

  const handleDeleteNode = (nodeId: string) => {
    const res = removeSceneNode(state, activeScene.id, nodeId);
    if (res.error) {
      setSceneNotice(res.error);
      return;
    }
    setState(res.state);
    if (selectedNodeId === nodeId && activeScene.nodes[0]) {
      setSelectedNodeId(activeScene.nodes[0].id);
    }
    setSceneNotice(null);
  };

  return (
    <div className="space-y-8">
      {/* Scene Lifecycle Grid (Single-Elevation Depth) */}
      <div>
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <div>
            <h3 className="font-display text-lg font-semibold text-[var(--mrk-ink)]">
              Level Streaming &amp; Scene Registry
            </h3>
            <p className="mt-1 text-xs text-[var(--mrk-muted)]">
              Preload standby levels into memory for zero-hitch switching, or unload unused scenes
              to reclaim desktop VRAM and arena budgets.
            </p>
          </div>
          <div className="font-mono text-xs tabular-nums text-[var(--mrk-muted)]">
            Resident Scene Memory:{' '}
            <strong className="text-[var(--mrk-ink)]">{residentMemoryMb} MB</strong>
          </div>
        </div>

        {sceneNotice && (
          <p role="alert" className="mt-4 rounded border border-amber-500/30 bg-amber-950/25 px-4 py-2.5 text-xs text-amber-200">
            {sceneNotice}
          </p>
        )}

        <div className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-3">
          {state.scenes.map((scene) => {
            const isActive = scene.status === 'active';
            const isLoaded = scene.status === 'loaded';
            return (
              <div
                key={scene.id}
                className={`rounded-lg border p-5 transition-colors ${
                  isActive
                    ? 'border-[var(--mrk-accent)] bg-[var(--mrk-surface-2)]'
                    : 'border-[var(--mrk-border)] bg-[var(--mrk-surface)]'
                }`}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-display text-sm font-semibold text-[var(--mrk-ink)]">
                    {scene.name}
                  </span>
                  <span
                    className={`font-mono text-[11px] ${
                      isActive
                        ? 'text-[var(--mrk-accent)]'
                        : isLoaded
                          ? 'text-emerald-400'
                          : 'text-[var(--mrk-muted)]'
                    }`}
                  >
                    {isActive ? 'Active' : isLoaded ? 'Loaded' : 'Unloaded'}
                  </span>
                </div>

                <p className="mt-1.5 font-mono text-[11px] tabular-nums text-[var(--mrk-muted)]">
                  {scene.assetPack} · {scene.memoryMb} MB · {scene.nodes.length} nodes
                </p>

                <div className="mt-4 flex flex-wrap items-center gap-2">
                  {!isActive && (
                    <button
                      type="button"
                      onClick={() => handleSwitch(scene.id)}
                      className="rounded mrk-btn-primary px-3 py-1.5 text-xs font-semibold text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      Switch Active
                    </button>
                  )}
                  {scene.status === 'unloaded' ? (
                    <button
                      type="button"
                      onClick={() => handleLoad(scene.id)}
                      className="rounded border border-[var(--mrk-border-strong)] px-3 py-1.5 text-xs font-medium text-[var(--mrk-ink)] hover:bg-[var(--mrk-hover)] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      Load Scene
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => handleUnload(scene.id)}
                      className="rounded border border-[var(--mrk-border)] px-3 py-1.5 text-xs font-medium text-[var(--mrk-muted)] hover:text-[var(--mrk-ink)] hover:bg-[var(--mrk-hover-subtle)] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      Unload
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Hierarchy Tree + Transform Cascade Inspector */}
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left 7 Cols: Interactive Scene Hierarchy Tree */}
        <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6 lg:col-span-7">
          <div className="flex items-center justify-between gap-3">
            <div>
              <h3 className="font-display text-lg font-semibold text-[var(--mrk-ink)]">
                Scene Hierarchy — {activeScene.name}
              </h3>
              <p className="mt-0.5 text-xs text-[var(--mrk-muted)]">
                Select any node to translate its local coordinates or reparent it. World transforms
                propagate deterministically down to all children.
              </p>
            </div>
            <FolderTree className="h-5 w-5 text-[var(--mrk-muted)] shrink-0" aria-hidden="true" />
          </div>

          <div className="mt-5 divide-y divide-white/[0.06] rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)]">
            {resolvedHierarchy.map((node) => {
              const isSelected = node.id === selectedNode.id;
              return (
                <div
                  key={node.id}
                  className={`flex items-center justify-between gap-3 px-4 py-3 text-xs transition-colors ${
                    isSelected ? 'bg-[var(--mrk-surface-2)]' : 'hover:bg-[var(--mrk-hover-subtle)]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => setSelectedNodeId(node.id)}
                    style={{ paddingLeft: `${node.depth * 18}px` }}
                    className="flex flex-1 items-center gap-2 text-left cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--mrk-accent)]"
                  >
                    <span className="font-mono text-[var(--mrk-muted)]" aria-hidden="true">
                      {node.depth === 0 ? '■' : '└'}
                    </span>
                    <span
                      className={`font-medium ${
                        isSelected ? 'text-[var(--mrk-accent)]' : 'text-[var(--mrk-ink)]'
                      }`}
                    >
                      {node.name}
                    </span>
                    <span className="text-[11px] text-[var(--mrk-muted)]">{node.kind}</span>
                  </button>

                  <div className="flex items-center gap-4 shrink-0">
                    <span className="font-mono text-[11px] tabular-nums text-[var(--mrk-muted)] hidden sm:inline">
                      World ({node.worldPosition.x}, {node.worldPosition.y}, {node.worldPosition.z})
                    </span>
                    {node.parentId !== null && (
                      <button
                        type="button"
                        onClick={() => handleDeleteNode(node.id)}
                        aria-label={`Remove ${node.name}`}
                        className="rounded p-1 text-[var(--mrk-muted)] hover:bg-[var(--mrk-track)] hover:text-[var(--mrk-ink)] cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right 5 Cols: Selected Node Inspector, Add Child & Rust Reference */}
        <div className="flex flex-col gap-6 lg:col-span-5">
          <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-6">
            <div className="flex items-baseline justify-between gap-2">
              <h3 className="font-display text-base font-semibold text-[var(--mrk-ink)]">
                Selected Node: {selectedNode.name}
              </h3>
              <span className="font-mono text-xs text-[var(--mrk-muted)]">{selectedNode.kind}</span>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-4 rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] p-3.5 font-mono text-xs tabular-nums">
              <div>
                <span className="block text-[11px] text-[var(--mrk-muted)]">Local Position</span>
                <span className="mt-1 block text-[var(--mrk-ink)]">
                  {selectedNode.localPosition.x}, {selectedNode.localPosition.y},{' '}
                  {selectedNode.localPosition.z}
                </span>
              </div>
              <div>
                <span className="block text-[11px] text-[var(--mrk-muted)]">Propagated World</span>
                <span className="mt-1 block text-[var(--mrk-accent)]">
                  {selectedNode.worldPosition.x}, {selectedNode.worldPosition.y},{' '}
                  {selectedNode.worldPosition.z}
                </span>
              </div>
            </div>

            {/* Translate Controls to watch child world positions cascade */}
            <div className="mt-4">
              <span className="block text-xs font-medium text-[var(--mrk-ink-secondary)]">
                Translate Local Offset (Cascades to {selectedNode.childCount} Direct Children)
              </span>
              <div className="mt-2 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() =>
                    setState((prev) =>
                      nudgeNodeLocalPosition(prev, activeScene.id, selectedNode.id, {
                        x: 2,
                        y: 0,
                        z: 0,
                      }),
                    )
                  }
                  className="rounded border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3 py-1.5 font-mono text-xs text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] cursor-pointer"
                >
                  +2.0 X
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setState((prev) =>
                      nudgeNodeLocalPosition(prev, activeScene.id, selectedNode.id, {
                        x: -2,
                        y: 0,
                        z: 0,
                      }),
                    )
                  }
                  className="rounded border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3 py-1.5 font-mono text-xs text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] cursor-pointer"
                >
                  -2.0 X
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setState((prev) =>
                      nudgeNodeLocalPosition(prev, activeScene.id, selectedNode.id, {
                        x: 0,
                        y: 1.5,
                        z: 0,
                      }),
                    )
                  }
                  className="rounded border border-[var(--mrk-border-strong)] bg-[var(--mrk-surface-2)] px-3 py-1.5 font-mono text-xs text-[var(--mrk-ink)] hover:bg-[var(--mrk-track)] cursor-pointer"
                >
                  +1.5 Y
                </button>
              </div>
            </div>

            {/* Reparent Selector */}
            {selectedNode.parentId !== null && (
              <div className="mt-4">
                <label htmlFor="reparent-select" className="block text-xs font-medium text-[var(--mrk-ink-secondary)]">
                  Reparent Under Node
                </label>
                <select
                  id="reparent-select"
                  value={selectedNode.parentId}
                  onChange={(e) => handleReparent(e.target.value)}
                  className="mt-1.5 w-full rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-bg-elevated)] px-3 py-2 text-xs text-[var(--mrk-ink)] focus:border-[var(--mrk-accent)] focus:outline-none"
                >
                  {resolvedHierarchy
                    .filter((n) => n.id !== selectedNode.id)
                    .map((candidate) => (
                      <option key={candidate.id} value={candidate.id}>
                        {candidate.name} ({candidate.kind})
                      </option>
                    ))}
                </select>
              </div>
            )}

            {/* Add Child Object Form */}
            <form onSubmit={handleAddObject} noValidate className="mt-5 border-t border-[var(--mrk-border)] pt-4">
              <label htmlFor="scene-child-name" className="block text-xs font-medium text-[var(--mrk-ink-secondary)]">
                Add Child Object under {selectedNode.name}
              </label>
              <div className="mt-2 flex gap-2">
                <input
                  id="scene-child-name"
                  type="text"
                  value={newObjName}
                  onChange={(e) => {
                    setNewObjName(e.target.value);
                    if (newObjError) setNewObjError(null);
                  }}
                  placeholder="e.g. BasaltArchway"
                  className="min-w-0 flex-1 rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-bg-elevated)] px-3 py-2 text-xs text-[var(--mrk-ink)] placeholder:text-[var(--mrk-muted)] focus:border-[var(--mrk-accent)] focus:outline-none"
                />
                <select
                  aria-label="Object kind"
                  value={newObjKind}
                  onChange={(e) => setNewObjKind(e.target.value as SceneNodeKind)}
                  className="rounded-md border border-[var(--mrk-border-strong)] bg-[var(--mrk-bg-elevated)] px-2.5 py-2 text-xs text-[var(--mrk-ink)]"
                >
                  <option value="mesh">mesh</option>
                  <option value="light">light</option>
                  <option value="audio">audio</option>
                  <option value="group">group</option>
                </select>
                <button
                  type="submit"
                  className="inline-flex items-center gap-1 rounded-md mrk-btn-primary px-3 py-2 text-xs font-semibold text-white whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Add</span>
                </button>
              </div>
              {newObjError && (
                <p role="alert" className="mt-1.5 text-xs text-rose-400">
                  {newObjError}
                </p>
              )}
            </form>
          </div>

          <div className="rounded-lg border border-[var(--mrk-border)] bg-[var(--mrk-surface)] p-5">
            <h3 className="font-display text-sm font-semibold text-[var(--mrk-ink)]">
              Safe Rust Scene Manager
            </h3>
            <pre className="mt-3 overflow-x-auto rounded border border-[var(--mrk-border)] bg-[var(--mrk-bg-elevated)] p-3.5 font-mono text-[11px] leading-relaxed text-[var(--mrk-ink)]">
              <code>{RUST_SCENE_MANAGER_CODE}</code>
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
