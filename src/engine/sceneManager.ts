export type SceneLifecycleStatus = 'active' | 'loaded' | 'unloaded';
export type SceneNodeKind = 'root' | 'group' | 'mesh' | 'light' | 'camera' | 'audio';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface SceneNode {
  id: string;
  parentId: string | null;
  name: string;
  kind: SceneNodeKind;
  localPosition: Vec3;
  active: boolean;
}

export interface ResolvedSceneNode extends SceneNode {
  depth: number;
  worldPosition: Vec3;
  childCount: number;
}

export interface GameScene {
  id: string;
  name: string;
  assetPack: string;
  status: SceneLifecycleStatus;
  memoryMb: number;
  nodes: SceneNode[];
  /** Monotonic id counter. Deletes do not recycle it. */
  nextNodeSerial: number;
}

export interface SceneManagerState {
  scenes: GameScene[];
  activeSceneId: string;
}

export function createInitialSceneManagerState(): SceneManagerState {
  return {
    activeSceneId: 'fjord-monolith',
    scenes: [
      {
        id: 'fjord-monolith',
        name: 'Fjord Monolith Exterior',
        assetPack: 'levels/fjord_monolith.mrk',
        status: 'active',
        memoryMb: 284,
        nextNodeSerial: 8,
        nodes: [
          {
            id: 'fm-root',
            parentId: null,
            name: 'WorldRoot',
            kind: 'root',
            localPosition: { x: 0, y: 0, z: 0 },
            active: true,
          },
          {
            id: 'fm-ruins',
            parentId: 'fm-root',
            name: 'BasaltRuinsGroup',
            kind: 'group',
            localPosition: { x: 12, y: 0, z: -24 },
            active: true,
          },
          {
            id: 'fm-obelisk',
            parentId: 'fm-ruins',
            name: 'CarvedMonolith_A',
            kind: 'mesh',
            localPosition: { x: -4, y: 6, z: 2 },
            active: true,
          },
          {
            id: 'fm-puddles',
            parentId: 'fm-ruins',
            name: 'WetBasaltCourtyard',
            kind: 'mesh',
            localPosition: { x: 0, y: 0, z: 8 },
            active: true,
          },
          {
            id: 'fm-rig',
            parentId: 'fm-root',
            name: 'PlayerCameraRig',
            kind: 'group',
            localPosition: { x: 0, y: 2, z: 10 },
            active: true,
          },
          {
            id: 'fm-cam',
            parentId: 'fm-rig',
            name: 'MainViewportCamera',
            kind: 'camera',
            localPosition: { x: 0, y: 1.7, z: 0 },
            active: true,
          },
          {
            id: 'fm-wind',
            parentId: 'fm-rig',
            name: 'FjordWindAudioBus',
            kind: 'audio',
            localPosition: { x: 0, y: 3, z: -4 },
            active: true,
          },
        ],
      },
      {
        id: 'basalt-cathedral',
        name: 'Basalt Cathedral Interior',
        assetPack: 'levels/basalt_cathedral.mrk',
        status: 'loaded',
        memoryMb: 218,
        nextNodeSerial: 5,
        nodes: [
          {
            id: 'bc-root',
            parentId: null,
            name: 'CathedralRoot',
            kind: 'root',
            localPosition: { x: 0, y: 0, z: 0 },
            active: true,
          },
          {
            id: 'bc-nave',
            parentId: 'bc-root',
            name: 'NaveColonnade',
            kind: 'group',
            localPosition: { x: 0, y: 0, z: -18 },
            active: true,
          },
          {
            id: 'bc-sunbeam',
            parentId: 'bc-nave',
            name: 'RTGISunPortalLight',
            kind: 'light',
            localPosition: { x: 8, y: 16, z: -6 },
            active: true,
          },
          {
            id: 'bc-floor',
            parentId: 'bc-nave',
            name: 'ReflectiveSlateFloor',
            kind: 'mesh',
            localPosition: { x: 0, y: 0, z: 0 },
            active: true,
          },
        ],
      },
      {
        id: 'foundry-core',
        name: 'Subterranean Foundry Core',
        assetPack: 'levels/foundry_core.mrk',
        status: 'unloaded',
        memoryMb: 196,
        nextNodeSerial: 4,
        nodes: [
          {
            id: 'fc-root',
            parentId: null,
            name: 'FoundryRoot',
            kind: 'root',
            localPosition: { x: 0, y: 0, z: 0 },
            active: true,
          },
          {
            id: 'fc-press',
            parentId: 'fc-root',
            name: 'HydraulicPressAssembly',
            kind: 'group',
            localPosition: { x: -6, y: 0, z: -14 },
            active: true,
          },
          {
            id: 'fc-furnace',
            parentId: 'fc-press',
            name: 'MoltenEmberEmitter',
            kind: 'light',
            localPosition: { x: 10, y: 2, z: -8 },
            active: true,
          },
        ],
      },
    ],
  };
}

/**
 * Traverses scene hierarchy in deterministic pre-order DFS and propagates
 * parent world positions down to children.
 */
export function resolveSceneHierarchy(nodes: SceneNode[]): ResolvedSceneNode[] {
  const byParent = new Map<string | null, SceneNode[]>();
  for (const node of nodes) {
    const list = byParent.get(node.parentId) ?? [];
    list.push(node);
    byParent.set(node.parentId, list);
  }

  const resolved: ResolvedSceneNode[] = [];

  const visit = (parentId: string | null, depth: number, parentWorld: Vec3) => {
    const children = byParent.get(parentId) ?? [];
    for (const child of children) {
      const worldPosition: Vec3 = {
        x: Number((parentWorld.x + child.localPosition.x).toFixed(2)),
        y: Number((parentWorld.y + child.localPosition.y).toFixed(2)),
        z: Number((parentWorld.z + child.localPosition.z).toFixed(2)),
      };
      const grandChildren = byParent.get(child.id) ?? [];
      resolved.push({
        ...child,
        depth,
        worldPosition,
        childCount: grandChildren.length,
      });
      visit(child.id, depth + 1, worldPosition);
    }
  };

  visit(null, 0, { x: 0, y: 0, z: 0 });
  return resolved;
}

export function loadScene(state: SceneManagerState, sceneId: string): SceneManagerState {
  return {
    ...state,
    scenes: state.scenes.map((s) =>
      s.id === sceneId && s.status === 'unloaded' ? { ...s, status: 'loaded' } : s,
    ),
  };
}

export function unloadScene(
  state: SceneManagerState,
  sceneId: string,
): { state: SceneManagerState; error: string | null } {
  if (state.activeSceneId === sceneId) {
    return {
      state,
      error: 'Switch to another scene before unloading the currently active level.',
    };
  }
  return {
    state: {
      ...state,
      scenes: state.scenes.map((s) =>
        s.id === sceneId ? { ...s, status: 'unloaded' } : s,
      ),
    },
    error: null,
  };
}

export function switchActiveScene(
  state: SceneManagerState,
  targetSceneId: string,
): SceneManagerState {
  if (!state.scenes.some((s) => s.id === targetSceneId)) return state;
  return {
    activeSceneId: targetSceneId,
    scenes: state.scenes.map((s) => {
      if (s.id === targetSceneId) return { ...s, status: 'active' };
      if (s.status === 'active') return { ...s, status: 'loaded' };
      return s;
    }),
  };
}

export function isDescendantOf(
  nodes: SceneNode[],
  candidateId: string,
  ancestorId: string,
): boolean {
  let cursor = nodes.find((n) => n.id === candidateId) ?? null;
  const visited = new Set<string>();
  while (cursor && cursor.parentId) {
    if (cursor.parentId === ancestorId) return true;
    if (visited.has(cursor.id)) break;
    visited.add(cursor.id);
    cursor = nodes.find((n) => n.id === cursor!.parentId) ?? null;
  }
  return false;
}

export function addSceneNode(
  state: SceneManagerState,
  sceneId: string,
  parentId: string,
  name: string,
  kind: SceneNodeKind,
  localPosition: Vec3,
): { state: SceneManagerState; error: string | null } {
  const trimmed = name.trim();
  if (!trimmed) {
    return { state, error: 'Enter a name for the new scene object.' };
  }
  const scene = state.scenes.find((s) => s.id === sceneId);
  if (!scene || scene.status === 'unloaded') {
    return { state, error: 'Load the scene before adding hierarchy objects.' };
  }
  if (!scene.nodes.some((n) => n.id === parentId)) {
    return { state, error: 'Selected parent node does not exist in this scene.' };
  }

  const serial = scene.nextNodeSerial;
  const nextId = `${sceneId.slice(0, 2)}-node-${serial}`;
  const newNode: SceneNode = {
    id: nextId,
    parentId,
    name: trimmed,
    kind,
    localPosition,
    active: true,
  };

  return {
    state: {
      ...state,
      scenes: state.scenes.map((s) =>
        s.id === sceneId
          ? { ...s, nodes: [...s.nodes, newNode], nextNodeSerial: serial + 1 }
          : s,
      ),
    },
    error: null,
  };
}

export function reparentSceneNode(
  state: SceneManagerState,
  sceneId: string,
  nodeId: string,
  newParentId: string,
): { state: SceneManagerState; error: string | null } {
  const scene = state.scenes.find((s) => s.id === sceneId);
  if (!scene) return { state, error: 'Scene not found.' };
  const node = scene.nodes.find((n) => n.id === nodeId);
  if (!node || node.parentId === null) {
    return { state, error: 'Cannot reparent the scene root node.' };
  }
  if (!scene.nodes.some((n) => n.id === newParentId)) {
    return { state, error: 'Selected parent node does not exist in this scene.' };
  }
  if (nodeId === newParentId || isDescendantOf(scene.nodes, newParentId, nodeId)) {
    return { state, error: 'Circular hierarchy blocked: cannot parent a node to its own descendant.' };
  }

  return {
    state: {
      ...state,
      scenes: state.scenes.map((s) =>
        s.id === sceneId
          ? {
              ...s,
              nodes: s.nodes.map((n) =>
                n.id === nodeId ? { ...n, parentId: newParentId } : n,
              ),
            }
          : s,
      ),
    },
    error: null,
  };
}

export function nudgeNodeLocalPosition(
  state: SceneManagerState,
  sceneId: string,
  nodeId: string,
  delta: Vec3,
): SceneManagerState {
  return {
    ...state,
    scenes: state.scenes.map((s) =>
      s.id === sceneId
        ? {
            ...s,
            nodes: s.nodes.map((n) =>
              n.id === nodeId
                ? {
                    ...n,
                    localPosition: {
                      x: Number((n.localPosition.x + delta.x).toFixed(2)),
                      y: Number((n.localPosition.y + delta.y).toFixed(2)),
                      z: Number((n.localPosition.z + delta.z).toFixed(2)),
                    },
                  }
                : n,
            ),
          }
        : s,
    ),
  };
}

export function removeSceneNode(
  state: SceneManagerState,
  sceneId: string,
  nodeId: string,
): { state: SceneManagerState; error: string | null } {
  const scene = state.scenes.find((s) => s.id === sceneId);
  if (!scene) return { state, error: 'Scene not found.' };
  const target = scene.nodes.find((n) => n.id === nodeId);
  if (!target || target.parentId === null) {
    return { state, error: 'Root scene node cannot be deleted.' };
  }

  // Remove target and all its descendants cleanly
  const toDelete = new Set<string>([nodeId]);
  let expanded = true;
  while (expanded) {
    expanded = false;
    for (const n of scene.nodes) {
      if (n.parentId && toDelete.has(n.parentId) && !toDelete.has(n.id)) {
        toDelete.add(n.id);
        expanded = true;
      }
    }
  }

  return {
    state: {
      ...state,
      scenes: state.scenes.map((s) =>
        s.id === sceneId
          ? { ...s, nodes: s.nodes.filter((n) => !toDelete.has(n.id)) }
          : s,
      ),
    },
    error: null,
  };
}

export function computeResidentSceneMemoryMb(state: SceneManagerState): number {
  return state.scenes
    .filter((s) => s.status !== 'unloaded')
    .reduce((sum, s) => sum + s.memoryMb, 0);
}

export const RUST_SCENE_MANAGER_CODE = `// crates/monorok-scene/src/hierarchy.rs
#![forbid(unsafe_code)]

use monorok_ecs::{Entity, Transform, World};

pub struct SceneNode {
    pub entity: Entity,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub local_transform: Transform,
    pub world_transform: Transform,
}

pub struct SceneManager {
    pub active_scene: SceneId,
    loaded_scenes: Vec<LoadedScene>,
}

impl SceneManager {
    pub fn switch_scene(&mut self, target: SceneId, world: &mut World) -> Result<(), SceneError> {
        self.ensure_loaded(target)?;
        self.active_scene = target;
        self.propagate_world_transforms(world);
        Ok(())
    }

    /// Deterministic breadth-first transform cascade from root -> descendants.
    pub fn propagate_world_transforms(&mut self, world: &mut World) {
        if let Some(scene) = self.active_scene_mut() {
            scene.cascade_transforms_deterministic(world);
        }
    }
}`;
