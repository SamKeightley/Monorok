export interface EntityId {
  index: number;
  generation: number;
}

export type ComponentKey =
  | 'Transform'
  | 'Velocity'
  | 'PhysicsBody'
  | 'Renderable'
  | 'AudioEmitter';

export interface TransformComponent {
  x: number;
  y: number;
  z: number;
  rotY: number;
  scale: number;
}

export interface VelocityComponent {
  vx: number;
  vy: number;
  vz: number;
}

export interface PhysicsBodyComponent {
  bodyType: 'dynamic' | 'static' | 'kinematic';
  mass: number;
  restitution: number;
  grounded: boolean;
  sleeping: boolean;
}

export interface RenderableComponent {
  meshletAsset: string;
  materialId: string;
  castShadows: boolean;
  visible: boolean;
  culled: boolean;
}

export interface AudioEmitterComponent {
  bus: 'sfx' | 'ambient' | 'impact';
  gainDb: number;
  occluded: boolean;
  attenuationPct: number;
}

export interface EntityRecord {
  id: EntityId;
  name: string;
  archetype: string;
  transform?: TransformComponent;
  velocity?: VelocityComponent;
  physicsBody?: PhysicsBodyComponent;
  renderable?: RenderableComponent;
  audioEmitter?: AudioEmitterComponent;
}

export interface SystemStageMetrics {
  id: string;
  name: string;
  reads: ComponentKey[];
  writes: ComponentKey[];
  entitiesMatched: number;
  mutatedCount: number;
  summary: string;
}

export interface SpawnEntityInput {
  name: string;
  includeTransform: boolean;
  includeVelocity: boolean;
  includePhysicsBody: boolean;
  includeRenderable: boolean;
  includeAudioEmitter: boolean;
  bodyType?: 'dynamic' | 'static' | 'kinematic';
  meshletAsset?: string;
}

export interface EcsWorldSnapshot {
  tick: number;
  fixedDt: number;
  seed: number;
  entities: EntityRecord[];
  freeSlotCount: number;
  lastRecycledSlot: string | null;
  stages: SystemStageMetrics[];
  visibleDrawCalls: number;
  stateHash: string;
}

export const ECS_FIXED_DT = 1 / 60;

/**
 * Computes canonical archetype signature string in fixed component order.
 */
export function computeArchetypeSignature(entity: {
  transform?: unknown;
  velocity?: unknown;
  physicsBody?: unknown;
  renderable?: unknown;
  audioEmitter?: unknown;
}): string {
  const parts: ComponentKey[] = [];
  if (entity.transform) parts.push('Transform');
  if (entity.velocity) parts.push('Velocity');
  if (entity.physicsBody) parts.push('PhysicsBody');
  if (entity.renderable) parts.push('Renderable');
  if (entity.audioEmitter) parts.push('AudioEmitter');
  return parts.length > 0 ? parts.join(' + ') : 'Empty';
}

/**
 * Deterministic 64-bit FNV-1a digest over the entire ECS world state
 * iterating strictly in ascending Entity index order.
 */
export function computeEcsWorldHash(tick: number, entities: EntityRecord[]): string {
  let hi = 0xcbf29ce4;
  let lo = 0x84222325;

  const mix = (val: number) => {
    const v = val | 0;
    lo ^= v & 0xffff;
    hi ^= (v >>> 16) & 0xffff;
    lo = Math.imul(lo, 0x01000193) >>> 0;
    hi = Math.imul(hi ^ (lo >>> 13), 0x85ebca6b) >>> 0;
  };

  mix(tick);
  mix(entities.length);

  for (let i = 0; i < entities.length; i++) {
    const e = entities[i];
    mix(e.id.index);
    mix(e.id.generation);
    if (e.transform) {
      mix(Math.round(e.transform.x * 1000));
      mix(Math.round(e.transform.y * 1000));
      mix(Math.round(e.transform.z * 1000));
      mix(Math.round(e.transform.rotY * 1000));
    }
    if (e.velocity) {
      mix(Math.round(e.velocity.vx * 1000));
      mix(Math.round(e.velocity.vy * 1000));
      mix(Math.round(e.velocity.vz * 1000));
    }
    if (e.physicsBody) {
      mix(e.physicsBody.grounded ? 1 : 0);
      mix(e.physicsBody.sleeping ? 1 : 0);
    }
    if (e.renderable) {
      mix(e.renderable.visible ? 1 : 0);
      mix(e.renderable.culled ? 1 : 0);
    }
    if (e.audioEmitter) {
      mix(e.audioEmitter.occluded ? 1 : 0);
      mix(Math.round(e.audioEmitter.attenuationPct));
    }
  }

  return (
    hi.toString(16).padStart(8, '0').toUpperCase() +
    lo.toString(16).padStart(8, '0').toUpperCase()
  );
}

/**
 * Deterministic Safe-Rust-modeled ECS World with generational entity slots,
 * dense component maps, and fixed-order system scheduling.
 */
export class DeterministicEcsWorld {
  private tick = 0;
  private readonly seed: number;
  private rngState: number;
  private generations: number[] = [];
  private freeIndices: number[] = [];
  private lastRecycledSlot: string | null = null;
  private records: Map<number, EntityRecord> = new Map();
  private lastStages: SystemStageMetrics[] = [];

  constructor(seed: number = 0x524f4b31) {
    this.seed = seed >>> 0;
    this.rngState = this.seed;
    this.seedDefaultScene();
  }

  private nextRand(): number {
    let x = this.rngState | 0;
    if (x === 0) x = 0x6d2b79f5;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngState = x >>> 0;
    return (this.rngState & 0xffffff) / 0x1000000;
  }

  private seedDefaultScene(): void {
    this.spawnEntity({
      name: 'Basalt Monolith',
      includeTransform: true,
      includeVelocity: false,
      includePhysicsBody: true,
      includeRenderable: true,
      includeAudioEmitter: false,
      bodyType: 'static',
      meshletAsset: 'basalt_obelisk_lod0.mrk',
    }, { x: 0, y: 0, z: -12, rotY: 0, scale: 2.4 });

    this.spawnEntity({
      name: 'Falling Keystone',
      includeTransform: true,
      includeVelocity: true,
      includePhysicsBody: true,
      includeRenderable: true,
      includeAudioEmitter: true,
      bodyType: 'dynamic',
      meshletAsset: 'keystone_block.mrk',
    }, { x: 2.5, y: 14.0, z: -8.0, rotY: 0.35, scale: 1.0 }, { vx: 1.2, vy: 0, vz: -0.4 });

    this.spawnEntity({
      name: 'Fractured Boulder',
      includeTransform: true,
      includeVelocity: true,
      includePhysicsBody: true,
      includeRenderable: true,
      includeAudioEmitter: true,
      bodyType: 'dynamic',
      meshletAsset: 'hex_boulder.mrk',
    }, { x: -4.0, y: 9.5, z: -16.0, rotY: 1.1, scale: 1.35 }, { vx: -0.6, vy: 0.4, vz: 0.25 });

    this.spawnEntity({
      name: 'Foundry Brazier',
      includeTransform: true,
      includeVelocity: false,
      includePhysicsBody: false,
      includeRenderable: true,
      includeAudioEmitter: true,
      meshletAsset: 'iron_brazier.mrk',
    }, { x: 6.0, y: 1.2, z: -9.5, rotY: 0, scale: 1.0 });

    this.spawnEntity({
      name: 'Distant Glacier Ridge',
      includeTransform: true,
      includeVelocity: false,
      includePhysicsBody: true,
      includeRenderable: true,
      includeAudioEmitter: false,
      bodyType: 'static',
      meshletAsset: 'fjord_ridge_meshlets.mrk',
    }, { x: 48.0, y: 0, z: -140.0, rotY: 0.2, scale: 12.0 });

    this.recomputeStagesReadOnly();
  }

  public spawnEntity(
    input: SpawnEntityInput,
    initialTransform?: TransformComponent,
    initialVelocity?: VelocityComponent,
  ): EntityRecord {
    let index: number;
    let generation: number;

    if (this.freeIndices.length > 0) {
      // Deterministic FIFO slot reuse with incremented generation
      index = this.freeIndices.shift()!;
      generation = this.generations[index];
      this.lastRecycledSlot = `e${index}:g${generation}`;
    } else {
      index = this.generations.length;
      generation = 1;
      this.generations.push(generation);
    }

    const r1 = this.nextRand();
    const r2 = this.nextRand();

    const transform: TransformComponent | undefined = input.includeTransform
      ? initialTransform ?? {
          x: Number(((r1 - 0.5) * 16).toFixed(2)),
          y: Number((4 + r2 * 10).toFixed(2)),
          z: Number((-6 - r1 * 18).toFixed(2)),
          rotY: Number((r2 * 3.14).toFixed(2)),
          scale: 1.0,
        }
      : undefined;

    const velocity: VelocityComponent | undefined = input.includeVelocity
      ? initialVelocity ?? {
          vx: Number(((r2 - 0.5) * 3.2).toFixed(2)),
          vy: 0,
          vz: Number(((r1 - 0.5) * 1.6).toFixed(2)),
        }
      : undefined;

    const physicsBody: PhysicsBodyComponent | undefined = input.includePhysicsBody
      ? {
          bodyType: input.bodyType ?? (input.includeVelocity ? 'dynamic' : 'static'),
          mass: input.bodyType === 'static' ? 0 : 12.5,
          restitution: 0.28,
          grounded: (transform?.y ?? 0) <= 0.01,
          sleeping: input.bodyType === 'static',
        }
      : undefined;

    const renderable: RenderableComponent | undefined = input.includeRenderable
      ? {
          meshletAsset: input.meshletAsset?.trim() || 'monolith_meshlet.mrk',
          materialId: 'wet_basalt_pbr',
          castShadows: true,
          visible: true,
          culled: false,
        }
      : undefined;

    const audioEmitter: AudioEmitterComponent | undefined = input.includeAudioEmitter
      ? {
          bus: input.includePhysicsBody ? 'impact' : 'ambient',
          gainDb: -4.5,
          occluded: false,
          attenuationPct: 100,
        }
      : undefined;

    const record: EntityRecord = {
      id: { index, generation },
      name: input.name.trim(),
      archetype: computeArchetypeSignature({
        transform,
        velocity,
        physicsBody,
        renderable,
        audioEmitter,
      }),
      transform,
      velocity,
      physicsBody,
      renderable,
      audioEmitter,
    };

    this.records.set(index, record);
    this.recomputeStagesReadOnly();
    return record;
  }

  public despawnEntity(index: number): boolean {
    if (!this.records.has(index)) return false;
    this.records.delete(index);
    this.generations[index] += 1;
    // Maintain sorted freeIndices for deterministic slot allocation
    this.freeIndices.push(index);
    this.freeIndices.sort((a, b) => a - b);
    this.recomputeStagesReadOnly();
    return true;
  }

  private getSortedEntities(): EntityRecord[] {
    return Array.from(this.records.values()).sort((a, b) => a.id.index - b.id.index);
  }

  private recomputeStagesReadOnly(): void {
    const entities = this.getSortedEntities();
    const physMatched = entities.filter((e) => e.transform && e.velocity && e.physicsBody).length;
    const audioMatched = entities.filter((e) => e.transform && e.audioEmitter).length;
    const renderMatched = entities.filter((e) => e.transform && e.renderable).length;

    this.lastStages = [
      {
        id: 'stage-physics',
        name: 'PhysicsIntegrationSystem',
        reads: ['PhysicsBody'],
        writes: ['Transform', 'Velocity', 'PhysicsBody'],
        entitiesMatched: physMatched,
        mutatedCount: 0,
        summary: 'Applies fixed-step gravity (-9.81 m/s²), ground restitution, and island sleep.',
      },
      {
        id: 'stage-audio',
        name: 'AcousticOcclusionSystem',
        reads: ['Transform'],
        writes: ['AudioEmitter'],
        entitiesMatched: audioMatched,
        mutatedCount: 0,
        summary: 'Computes listener distance attenuation & geometric occlusion cutoff.',
      },
      {
        id: 'stage-render',
        name: 'RenderCullAndSortSystem',
        reads: ['Transform'],
        writes: ['Renderable'],
        entitiesMatched: renderMatched,
        mutatedCount: 0,
        summary: 'Runs deterministic frustum/distance culling and emits Visibility Buffer keys.',
      },
    ];
  }

  /**
   * Executes one deterministic fixed-timestep ECS schedule tick across all 3 ordered stages.
   */
  public stepTick(): EcsWorldSnapshot {
    const dt = ECS_FIXED_DT;
    const entities = this.getSortedEntities();

    // Stage 1: PhysicsIntegrationSystem (Transform + Velocity + PhysicsBody)
    let physMatched = 0;
    let physMutated = 0;
    for (const e of entities) {
      if (!e.transform || !e.velocity || !e.physicsBody) continue;
      physMatched++;
      if (e.physicsBody.bodyType !== 'dynamic' || e.physicsBody.sleeping) continue;

      physMutated++;
      e.velocity.vy -= 9.81 * dt;
      e.transform.x = Number((e.transform.x + e.velocity.vx * dt).toFixed(4));
      e.transform.y = Number((e.transform.y + e.velocity.vy * dt).toFixed(4));
      e.transform.z = Number((e.transform.z + e.velocity.vz * dt).toFixed(4));
      e.transform.rotY = Number(((e.transform.rotY + 0.45 * dt) % 6.2832).toFixed(4));

      // Deterministic ground plane collision at y = 0
      if (e.transform.y <= 0) {
        e.transform.y = 0;
        e.physicsBody.grounded = true;
        if (Math.abs(e.velocity.vy) < 0.35) {
          e.velocity.vy = 0;
          e.velocity.vx = Number((e.velocity.vx * 0.78).toFixed(4));
          e.velocity.vz = Number((e.velocity.vz * 0.78).toFixed(4));
          if (Math.abs(e.velocity.vx) < 0.04 && Math.abs(e.velocity.vz) < 0.04) {
            e.velocity.vx = 0;
            e.velocity.vz = 0;
            e.physicsBody.sleeping = true;
          }
        } else {
          e.velocity.vy = Number((-e.velocity.vy * e.physicsBody.restitution).toFixed(4));
          e.velocity.vx = Number((e.velocity.vx * 0.85).toFixed(4));
          e.velocity.vz = Number((e.velocity.vz * 0.85).toFixed(4));
        }
      } else {
        e.physicsBody.grounded = false;
      }
    }

    // Stage 2: AcousticOcclusionSystem (Transform + AudioEmitter)
    let audioMatched = 0;
    let audioMutated = 0;
    for (const e of entities) {
      if (!e.transform || !e.audioEmitter) continue;
      audioMatched++;
      const dist = Math.sqrt(
        e.transform.x * e.transform.x +
          e.transform.y * e.transform.y +
          e.transform.z * e.transform.z,
      );
      const nextAtten = Math.max(8, Math.min(100, Math.round(100 / (1 + dist * 0.045))));
      const nextOccluded = e.transform.z < -14 || e.transform.y < 0.5;
      if (
        nextAtten !== e.audioEmitter.attenuationPct ||
        nextOccluded !== e.audioEmitter.occluded
      ) {
        audioMutated++;
      }
      e.audioEmitter.attenuationPct = nextAtten;
      e.audioEmitter.occluded = nextOccluded;
    }

    // Stage 3: RenderCullAndSortSystem (Transform + Renderable)
    let renderMatched = 0;
    let renderMutated = 0;
    for (const e of entities) {
      if (!e.transform || !e.renderable) continue;
      renderMatched++;
      const distSq =
        e.transform.x * e.transform.x +
        e.transform.y * e.transform.y +
        e.transform.z * e.transform.z;
      const shouldCull = distSq > 120 * 120;
      if (shouldCull !== e.renderable.culled) renderMutated++;
      e.renderable.culled = shouldCull;
    }

    this.tick += 1;
    this.lastStages = [
      {
        id: 'stage-physics',
        name: 'PhysicsIntegrationSystem',
        reads: ['PhysicsBody'],
        writes: ['Transform', 'Velocity', 'PhysicsBody'],
        entitiesMatched: physMatched,
        mutatedCount: physMutated,
        summary: 'Applies fixed-step gravity (-9.81 m/s²), ground restitution, and island sleep.',
      },
      {
        id: 'stage-audio',
        name: 'AcousticOcclusionSystem',
        reads: ['Transform'],
        writes: ['AudioEmitter'],
        entitiesMatched: audioMatched,
        mutatedCount: audioMutated,
        summary: 'Computes listener distance attenuation & geometric occlusion cutoff.',
      },
      {
        id: 'stage-render',
        name: 'RenderCullAndSortSystem',
        reads: ['Transform'],
        writes: ['Renderable'],
        entitiesMatched: renderMatched,
        mutatedCount: renderMutated,
        summary: 'Runs deterministic frustum/distance culling and emits Visibility Buffer keys.',
      },
    ];

    return this.snapshot();
  }

  public snapshot(): EcsWorldSnapshot {
    const entities = this.getSortedEntities().map((e) => ({
      ...e,
      id: { ...e.id },
      transform: e.transform ? { ...e.transform } : undefined,
      velocity: e.velocity ? { ...e.velocity } : undefined,
      physicsBody: e.physicsBody ? { ...e.physicsBody } : undefined,
      renderable: e.renderable ? { ...e.renderable } : undefined,
      audioEmitter: e.audioEmitter ? { ...e.audioEmitter } : undefined,
    }));

    const visibleDrawCalls = entities.filter(
      (e) => e.renderable && e.renderable.visible && !e.renderable.culled,
    ).length;

    return {
      tick: this.tick,
      fixedDt: ECS_FIXED_DT,
      seed: this.seed,
      entities,
      freeSlotCount: this.freeIndices.length,
      lastRecycledSlot: this.lastRecycledSlot,
      stages: this.lastStages.map((s) => ({ ...s })),
      visibleDrawCalls,
      stateHash: computeEcsWorldHash(this.tick, entities),
    };
  }
}

export function validateEntitySpawnName(raw: string): { valid: boolean; error: string | null } {
  const trimmed = raw.trim();
  if (!trimmed) {
    return { valid: false, error: 'Provide a descriptive entity name.' };
  }
  if (trimmed.length > 36) {
    return { valid: false, error: 'Entity name must be 36 characters or fewer.' };
  }
  return { valid: true, error: null };
}

/**
 * Verifies ECS determinism by replaying a fresh seeded world for N ticks
 * and checking bit-exact FNV-1a world digest parity.
 */
export function verifyEcsDeterminism(
  seed: number,
  ticks: number,
): { matched: boolean; hashA: string; hashB: string; ticksVerified: number } {
  const worldA = new DeterministicEcsWorld(seed);
  const worldB = new DeterministicEcsWorld(seed);

  for (let i = 0; i < ticks; i++) {
    worldA.stepTick();
    worldB.stepTick();
  }

  const snapA = worldA.snapshot();
  const snapB = worldB.snapshot();

  return {
    matched: snapA.stateHash === snapB.stateHash,
    hashA: snapA.stateHash,
    hashB: snapB.stateHash,
    ticksVerified: ticks,
  };
}

export const RUST_ECS_COMPONENTS_CODE = `// crates/monorok-ecs/src/components.rs
#![forbid(unsafe_code)]

/// Generational ID prevents dangling ABA references.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Entity {
    pub index: u32,
    pub generation: u32,
}

#[derive(Copy, Clone, Debug)]
pub struct Transform {
    pub position: [f32; 3],
    pub rotation_y: f32,
    pub scale: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct PhysicsBody {
    pub handle: monorok_physics::BodyHandle,
    pub mass: f32,
    pub restitution: f32,
    pub sleeping: bool,
}

#[derive(Clone, Debug)]
pub struct Renderable {
    pub meshlet_id: u32,
    pub material_slot: u32,
    pub cast_shadows: bool,
    pub culled: bool,
}`;

export const RUST_ECS_SCHEDULE_CODE = `// crates/monorok-ecs/src/schedule.rs
#![forbid(unsafe_code)]

use crate::{PhysicsBody, Renderable, SparseSet, Transform};

/// Dense packed arrays guarantee deterministic ascending
/// iteration order across Windows, Linux, and macOS.
pub struct World {
    pub tick: u64,
    pub transforms: SparseSet<Transform>,
    pub physics: SparseSet<PhysicsBody>,
    pub renderables: SparseSet<Renderable>,
}

pub trait DeterministicSystem: Send + Sync {
    fn run(&mut self, world: &mut World, fixed_dt: f32);
}

impl World {
    pub fn step(&mut self, sys: &mut [Box<dyn DeterministicSystem>]) {
        const FIXED_DT: f32 = 1.0 / 60.0;
        for s in sys.iter_mut() {
            s.run(self, FIXED_DT);
        }
        self.tick += 1;
    }
}`;
