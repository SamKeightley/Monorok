// Monorok Engine — GPU Compute X-Ray Particle Simulation & Zero-Readback Deformable BLAS Quad Expansion
//
// Entry points:
//   0. `csParticleWrite`          : `[numthreads(64, 1, 1)]` Scatter-writes setup records into emitters,
//                                   action states, players, group items, and child pools.
//   1. `csParticlePlayer`         : `[numthreads(64, 1, 1)]` Executes per-player parent transform updates,
//                                   play/stop commands, and group timeline scheduling.
//   2. `csParticleEffectMain`     : `[numthreads(64, 1, 1)]` Simulates 1 main emitter per 64-thread workgroup
//                                   (all 31 X-Ray `PAction`s, 11 `PDomain`s, Perlin turbulence, level grid
//                                   collision, child pool spawns, and sprite output to `gRenderData`).
//   3. `csParticleEffectChild`    : `[numthreads(64, 1, 1)]` Simulates 1 child-pool emitter per workgroup.
//   4. `csParticleFinish`         : `[numthreads(64, 1, 1)]` Resolves per-player active/completion status.
//   5. `csParticleExpandQuads`    : `[numthreads(64, 1, 1)]` Billboards simulated `gRenderData` slots into
//                                   4-vertex deformable RT BLAS quads (`gExpOutPackedVerts` + `gExpOutBlasPositionsF32`).
//   6. `csParticleClearTailQuads` : `[numthreads(64, 1, 1)]` Collapses unused tail quads in pooled meshes.

static const uint THREADS = 64u;
static const uint MAX_ACTIONS = 16u;
static const uint ACTION_VECS = 31u;
static const uint DEF_DWORDS = 32u;
static const uint EMITTER_DWORDS = 32u;
static const uint PLAYER_DWORDS = 16u;
static const uint ITEM_DWORDS = 16u;
static const uint POOL_DWORDS = 8u;
static const uint PARTICLE_VECS = 5u;
static const uint RENDER_TEXELS = 6u;
static const uint KILL_WORDS = 512u;
static const uint NO_INDEX = 0xFFFFFFFFu;

static const uint EF_PLAYING = 1u;
static const uint EF_DEFERRED = 2u;
static const uint EF_INUSE = 4u;
static const uint EF_RELATED = 8u;
static const uint EF_REWIND = 16u;
static const uint EF_CLEARED = 32u;
static const uint EF_DIRTY = 64u;
static const uint EF_CHILD = 128u;

static const uint PF_PLAYING = 1u;
static const uint PF_DEFERRED = 2u;

static const uint CMD_UPDATE_PARENT = 1u;
static const uint CMD_STOP = 2u;
static const uint CMD_STOP_DEFERRED = 4u;
static const uint CMD_PLAY = 8u;
static const uint CMD_ON_FRAME = 16u;

static const uint IF_DEFERRED_STOP = 1u;
static const uint IF_ON_PLAY_CHILD = 1u << 1u;
static const uint IF_ENABLED = 4u;
static const uint IF_ON_PLAY_REWIND = 1u << 4u;
static const uint IF_ON_BIRTH_CHILD = 1u << 5u;
static const uint IF_ON_DEAD_CHILD = 1u << 6u;

static const uint DF_FRAMED = 1u << 10u;
static const uint DF_ANIMATED = 1u << 11u;
static const uint DF_RANDOM_FRAME = 1u << 12u;
static const uint DF_RANDOM_PLAYBACK = 1u << 13u;
static const uint DF_TIME_LIMIT = 1u << 14u;
static const uint DF_ALIGN_TO_PATH = 1u << 15u;
static const uint DF_COLLISION = 1u << 16u;
static const uint DF_COLLISION_DEL = 1u << 17u;
static const uint DF_VELOCITY_SCALE = 1u << 18u;
static const uint DF_WORLD_ALIGN = 1u << 20u;
static const uint DF_FACE_ALIGN = 1u << 21u;

static const uint AF_ALLOW_ROTATE = 1u << 1u;
static const uint AF_SINGLE_SIZE = 1u << 29u;
static const uint AF_VERTEXB_TRACKS = 1u << 31u;

static const uint PD_POINT = 0u;
static const uint PD_LINE = 1u;
static const uint PD_TRIANGLE = 2u;
static const uint PD_PLANE = 3u;
static const uint PD_BOX = 4u;
static const uint PD_SPHERE = 5u;
static const uint PD_CYLINDER = 6u;
static const uint PD_CONE = 7u;
static const uint PD_BLOB = 8u;
static const uint PD_DISC = 9u;
static const uint PD_RECTANGLE = 10u;

static const uint PA_AVOID = 0u;
static const uint PA_BOUNCE = 1u;
static const uint PA_COPY_VERTEXB = 3u;
static const uint PA_DAMPING = 4u;
static const uint PA_EXPLOSION = 5u;
static const uint PA_FOLLOW = 6u;
static const uint PA_GRAVITATE = 7u;
static const uint PA_GRAVITY = 8u;
static const uint PA_JET = 9u;
static const uint PA_KILL_OLD = 10u;
static const uint PA_MATCH_VELOCITY = 11u;
static const uint PA_MOVE = 12u;
static const uint PA_ORBIT_LINE = 13u;
static const uint PA_ORBIT_POINT = 14u;
static const uint PA_RANDOM_ACCEL = 15u;
static const uint PA_RANDOM_DISPLACE = 16u;
static const uint PA_RANDOM_VELOCITY = 17u;
static const uint PA_RESTORE = 18u;
static const uint PA_SINK = 19u;
static const uint PA_SINK_VELOCITY = 20u;
static const uint PA_SOURCE = 21u;
static const uint PA_SPEED_LIMIT = 22u;
static const uint PA_TARGET_COLOR = 23u;
static const uint PA_TARGET_SIZE = 24u;
static const uint PA_TARGET_ROTATE = 25u;
static const uint PA_TARGET_ROTATE_D = 26u;
static const uint PA_TARGET_VELOCITY = 27u;
static const uint PA_TARGET_VELOCITY_D = 28u;
static const uint PA_VORTEX = 29u;
static const uint PA_TURBULENCE = 30u;
static const uint PA_SCATTER = 31u;

static const float P_MAXFLOAT = 1.0e16;
static const float P_EPS_S = 0.0000001;
static const float P_EPS = 0.0000100;
static const float ONE_OVER_SQRT_2PI = 0.398942280401;
static const float FDT_STEP = 0.033;
static const uint UDT_STEP = 33u;
static const float FLT_MIN_NORMAL = 1.175494351e-38;

static const uint E_DEF = 0u;
static const uint E_FLAGS = 1u;
static const uint E_COUNT = 2u;
static const uint E_MEMDT = 3u;
static const uint E_ELAPSED = 4u;
static const uint E_SEED = 5u;
static const uint E_STEP = 6u;
static const uint E_SLOT = 7u;
static const uint E_ACTIONSTATE = 8u;
static const uint E_FRAMEMS = 9u;
static const uint E_ITEM = 11u;
static const uint E_M = 12u;
static const uint E_VEL = 28u;
static const uint E_REGION = 31u;

static const uint P_KIND = 0u;
static const uint P_FLAGS = 1u;
static const uint P_FIRSTITEM = 2u;
static const uint P_ITEMCOUNT = 3u;
static const uint P_TIME = 4u;
static const uint P_TIMELIMIT = 5u;
static const uint P_EMITTER = 6u;

static const uint I_EMITTER = 0u;
static const uint I_FLAGS = 1u;
static const uint I_TIME0 = 2u;
static const uint I_TIME1 = 3u;
static const uint I_POOLPLAY = 4u;
static const uint I_POOLBIRTH = 5u;
static const uint I_POOLDEAD = 6u;

static const uint PO_FIRST = 0u;
static const uint PO_COUNT = 1u;

static const uint D_FLAGS = 0u;
static const uint D_MAX = 1u;
static const uint D_ACTIONFIRST = 2u;
static const uint D_ACTIONCOUNT = 3u;
static const uint D_FRAMESIZE = 4u;
static const uint D_FRAMEDIMX = 6u;
static const uint D_FRAMECOUNT = 7u;
static const uint D_FRAMESPEED = 8u;
static const uint D_TIMELIMIT = 9u;
static const uint D_FRICTION = 10u;
static const uint D_RESILIENCE = 11u;
static const uint D_CUTOFF = 12u;
static const uint D_VELSCALE = 13u;
static const uint D_APROT = 16u;

struct GpuXrayParticleUniforms
{
    uint actionsOffset;
    uint noisePermOffset;
    uint noiseGradOffset;
    uint cellsOffset;
    uint cellTrisOffset;
    uint trisOffset;
    uint writeCount;
    uint commandsOffset;
    uint commandCount;
    uint effectsOffset;
    uint effectCount;
    uint childrenOffset;
    uint childCount;
    uint playersOffset;
    uint playerListCount;
    uint forceRender;
};

struct FMatrix
{
    float3 i;
    float3 j;
    float3 k;
    float3 c;
};

[[vk::binding(0, 0)]] StructuredBuffer<GpuXrayParticleUniforms> gPartUni;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gStaticTables;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gCollisionTables;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gFrameInputs;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gEmitters;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gActionStates;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint4> gParticles;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> gPlayers;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> gItems;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> gPools;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> gStatus;
[[vk::binding(11, 0)]] RWStructuredBuffer<float4> gRenderData;

groupshared uint4 g_action[496];
groupshared uint g_emitter;
groupshared uint g_def;
groupshared uint g_flags;
groupshared uint g_count;
groupshared uint g_mem_dt;
groupshared float g_elapsed;
groupshared uint g_seed;
groupshared uint g_step;
groupshared uint g_slot;
groupshared uint g_action_state;
groupshared uint g_action_count;
groupshared uint g_item;
groupshared uint g_region;
groupshared uint g_frame_ms;
groupshared uint g_max;
groupshared uint g_run_state;
groupshared uint g_steps;
groupshared uint g_break;
groupshared uint g_rate;
groupshared float g_tm_max;
groupshared float g_state[16];
groupshared uint g_silent[16];
groupshared uint g_kill[512];

float3 div_v(float3 a, float s)
{
    if (abs(s) <= 1e-7)
    {
        return float3(0.0, 0.0, 0.0);
    }
    return float3(a.x / s, a.y / s, a.z / s);
}

float3 div_r(float3 a, float s)
{
    if (abs(s) <= 1e-7)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float invs = 1.0 / s;
    return float3(a.x * invs, a.y * invs, a.z * invs);
}

float length2(float3 a)
{
    return a.x * a.x + a.y * a.y + a.z * a.z;
}

float len_v(float3 a)
{
    return sqrt(length2(a));
}

float3 normalize_safe(float3 a)
{
    float m = length2(a);
    if (m > FLT_MIN_NORMAL)
    {
        float s = sqrt(1.0 / m);
        return float3(a.x * s, a.y * s, a.z * s);
    }
    return a;
}

float3 cross3(float3 a, float3 b)
{
    return float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

float dot3(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

uint particle_hash(uint v)
{
    uint x = v;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

struct FRandom
{
    uint hold;
};

FRandom make_random(uint seed, uint step, uint action, uint index)
{
    FRandom r;
    r.hold = particle_hash(seed ^ particle_hash(step ^ particle_hash(action ^ particle_hash(index))));
    return r;
}

int rand_i(inout FRandom r)
{
    r.hold = r.hold * 214013u + 2531011u;
    return int((r.hold >> 16u) & 0x7fffu);
}

float rand_f(inout FRandom r)
{
    return float(rand_i(r)) / 32767.0;
}

uint child_seed(uint parent_seed, uint step, uint kind, uint index)
{
    return particle_hash(
        parent_seed ^ particle_hash((0xC41D0000u + kind) ^ particle_hash(step ^ particle_hash(index + 0x51ED27u)))
    );
}

uint particle_color(float a, float r, float g, float b)
{
    uint ca = uint(clamp(int(floor(a * 255.0)), 0, 255));
    uint cr = uint(clamp(int(floor(r * 255.0)), 0, 255));
    uint cg = uint(clamp(int(floor(g * 255.0)), 0, 255));
    uint cb = uint(clamp(int(floor(b * 255.0)), 0, 255));
    return (ca << 24u) | (cr << 16u) | (cg << 8u) | cb;
}

float def_f(uint d, uint field)
{
    return asfloat(gStaticTables[d * DEF_DWORDS + field]);
}

uint def_u(uint d, uint field)
{
    return gStaticTables[d * DEF_DWORDS + field];
}

uint def_flags()
{
    return def_u(g_def, D_FLAGS);
}

float emitter_f(uint e, uint field)
{
    return asfloat(gEmitters[e * EMITTER_DWORDS + field]);
}

uint emitter_u(uint e, uint field)
{
    return gEmitters[e * EMITTER_DWORDS + field];
}

void set_emitter_u(uint e, uint field, uint v)
{
    gEmitters[e * EMITTER_DWORDS + field] = v;
}

void set_emitter_f(uint e, uint field, float v)
{
    gEmitters[e * EMITTER_DWORDS + field] = asuint(v);
}

uint table_action_kind(uint action_idx)
{
    return gStaticTables[gPartUni[0].actionsOffset + action_idx * ACTION_VECS * 4u];
}

uint4 load_table_action_vec(uint vec_idx)
{
    uint base = gPartUni[0].actionsOffset + vec_idx * 4u;
    return uint4(
        gStaticTables[base + 0u],
        gStaticTables[base + 1u],
        gStaticTables[base + 2u],
        gStaticTables[base + 3u]
    );
}

void stop_emitter_common(uint e, bool deferred)
{
    uint d = emitter_u(e, E_DEF);
    uint first = def_u(d, D_ACTIONFIRST);
    uint n = def_u(d, D_ACTIONCOUNT);
    uint astate = emitter_u(e, E_ACTIONSTATE);
    for (uint a = 0u; a < n; ++a)
    {
        if (table_action_kind(first + a) == PA_SOURCE)
        {
            gActionStates[astate + a * 2u + 1u] = 1u;
        }
    }
    uint flags = emitter_u(e, E_FLAGS) | EF_DIRTY;
    if (!deferred)
    {
        set_emitter_u(e, E_COUNT, 0u);
        flags = flags & ~EF_PLAYING;
    }
    else
    {
        flags = flags | EF_DEFERRED;
    }
    set_emitter_u(e, E_FLAGS, flags);
}

void play_emitter_common(uint e)
{
    uint d = emitter_u(e, E_DEF);
    uint first = def_u(d, D_ACTIONFIRST);
    uint n = def_u(d, D_ACTIONCOUNT);
    uint astate = emitter_u(e, E_ACTIONSTATE);
    for (uint a = 0u; a < n; ++a)
    {
        uint kind = table_action_kind(first + a);
        if (kind == PA_SOURCE)
        {
            gActionStates[astate + a * 2u + 1u] = 0u;
        }
        if (kind == PA_EXPLOSION || kind == PA_TURBULENCE)
        {
            gActionStates[astate + a * 2u] = asuint(0.0);
        }
    }
    set_emitter_u(e, E_FLAGS, (emitter_u(e, E_FLAGS) & ~EF_DEFERRED) | EF_PLAYING | EF_DIRTY);
}

void set_frame_ms(uint e, uint ms)
{
    if (e != NO_INDEX)
    {
        set_emitter_u(e, E_FRAMEMS, ms);
    }
}

void item_stop(uint item, bool deferred)
{
    uint e = gItems[item * ITEM_DWORDS + I_EMITTER];
    if (e != NO_INDEX)
    {
        stop_emitter_common(e, deferred);
    }
    for (uint k = 0u; k < 3u; ++k)
    {
        uint pool = gItems[item * ITEM_DWORDS + I_POOLPLAY + k];
        if (pool == NO_INDEX)
        {
            continue;
        }
        uint first = gPools[pool * POOL_DWORDS + PO_FIRST];
        uint n = gPools[pool * POOL_DWORDS + PO_COUNT];
        for (uint c = 0u; c < n; ++c)
        {
            if ((emitter_u(first + c, E_FLAGS) & EF_INUSE) == 0u)
            {
                continue;
            }
            stop_emitter_common(first + c, deferred);
            if (!deferred)
            {
                set_emitter_u(
                    first + c,
                    E_FLAGS,
                    (emitter_u(first + c, E_FLAGS) & ~(EF_INUSE | EF_RELATED | EF_REWIND)) | EF_DIRTY
                );
            }
        }
    }
}

void item_frame_ms(uint item, uint ms)
{
    set_frame_ms(gItems[item * ITEM_DWORDS + I_EMITTER], ms);
    for (uint k = 0u; k < 3u; ++k)
    {
        uint pool = gItems[item * ITEM_DWORDS + I_POOLPLAY + k];
        if (pool == NO_INDEX)
        {
            continue;
        }
        uint first = gPools[pool * POOL_DWORDS + PO_FIRST];
        uint n = gPools[pool * POOL_DWORDS + PO_COUNT];
        for (uint c = 0u; c < n; ++c)
        {
            set_frame_ms(first + c, ms);
        }
    }
}

void player_command(uint player, uint ops, uint ms, FMatrix m, float3 vel)
{
    uint pb = player * PLAYER_DWORDS;
    bool is_group = (gPlayers[pb + P_KIND] == 1u);
    uint first_item = gPlayers[pb + P_FIRSTITEM];
    uint item_count = gPlayers[pb + P_ITEMCOUNT];
    if ((ops & CMD_UPDATE_PARENT) != 0u)
    {
        uint count = is_group ? item_count : 1u;
        for (uint k = 0u; k < count; ++k)
        {
            uint e = is_group ? gItems[(first_item + k) * ITEM_DWORDS + I_EMITTER] : gPlayers[pb + P_EMITTER];
            if (e == NO_INDEX)
            {
                continue;
            }
            set_emitter_f(e, E_M + 0u, m.i.x);
            set_emitter_f(e, E_M + 1u, m.i.y);
            set_emitter_f(e, E_M + 2u, m.i.z);
            set_emitter_f(e, E_M + 4u, m.j.x);
            set_emitter_f(e, E_M + 5u, m.j.y);
            set_emitter_f(e, E_M + 6u, m.j.z);
            set_emitter_f(e, E_M + 8u, m.k.x);
            set_emitter_f(e, E_M + 9u, m.k.y);
            set_emitter_f(e, E_M + 10u, m.k.z);
            set_emitter_f(e, E_M + 12u, m.c.x);
            set_emitter_f(e, E_M + 13u, m.c.y);
            set_emitter_f(e, E_M + 14u, m.c.z);
            set_emitter_f(e, E_VEL + 0u, vel.x);
            set_emitter_f(e, E_VEL + 1u, vel.y);
            set_emitter_f(e, E_VEL + 2u, vel.z);
        }
    }
    if ((ops & CMD_STOP) != 0u)
    {
        bool deferred = (ops & CMD_STOP_DEFERRED) != 0u;
        if (is_group)
        {
            uint f = gPlayers[pb + P_FLAGS];
            gPlayers[pb + P_FLAGS] = deferred ? (f | PF_DEFERRED) : (f & ~PF_PLAYING);
            for (uint k = 0u; k < item_count; ++k)
            {
                item_stop(first_item + k, deferred);
            }
        }
        else
        {
            uint e = gPlayers[pb + P_EMITTER];
            if (e != NO_INDEX)
            {
                stop_emitter_common(e, deferred);
            }
        }
    }
    if ((ops & CMD_PLAY) != 0u)
    {
        if (is_group)
        {
            gPlayers[pb + P_TIME] = asuint(0.0);
            gPlayers[pb + P_FLAGS] = (gPlayers[pb + P_FLAGS] & ~PF_DEFERRED) | PF_PLAYING;
        }
        else
        {
            uint e = gPlayers[pb + P_EMITTER];
            if (e != NO_INDEX)
            {
                play_emitter_common(e);
            }
        }
    }
    if ((ops & CMD_ON_FRAME) != 0u)
    {
        if (!is_group)
        {
            set_frame_ms(gPlayers[pb + P_EMITTER], ms);
            return;
        }
        uint f = gPlayers[pb + P_FLAGS];
        if ((f & PF_PLAYING) == 0u)
        {
            return;
        }
        float ct = asfloat(gPlayers[pb + P_TIME]);
        float fdt = float(ms) / 1000.0;
        for (uint k = 0u; k < item_count; ++k)
        {
            uint item = first_item + k;
            uint iflags = gItems[item * ITEM_DWORDS + I_FLAGS];
            if ((iflags & IF_ENABLED) == 0u)
            {
                continue;
            }
            uint e = gItems[item * ITEM_DWORDS + I_EMITTER];
            float t0 = asfloat(gItems[item * ITEM_DWORDS + I_TIME0]);
            float t1 = asfloat(gItems[item * ITEM_DWORDS + I_TIME1]);
            if (e != NO_INDEX && (emitter_u(e, E_FLAGS) & EF_PLAYING) != 0u)
            {
                if (ct <= t1 && ct + fdt >= t1)
                {
                    item_stop(item, (iflags & IF_DEFERRED_STOP) != 0u);
                }
            }
            else if ((f & PF_DEFERRED) == 0u)
            {
                if (ct <= t0 && ct + fdt >= t0 && e != NO_INDEX)
                {
                    play_emitter_common(e);
                }
            }
        }
        ct += fdt;
        gPlayers[pb + P_TIME] = asuint(ct);
        float limit = asfloat(gPlayers[pb + P_TIMELIMIT]);
        if (ct > limit && limit > 0.0 && (f & PF_DEFERRED) == 0u)
        {
            gPlayers[pb + P_FLAGS] = f | PF_DEFERRED;
            for (uint k2 = 0u; k2 < item_count; ++k2)
            {
                item_stop(first_item + k2, true);
            }
        }
        for (uint k3 = 0u; k3 < item_count; ++k3)
        {
            item_frame_ms(first_item + k3, ms);
        }
    }
}

void player_finish(uint player)
{
    uint pb = player * PLAYER_DWORDS;
    if (gPlayers[pb + P_KIND] != 1u)
    {
        uint e = gPlayers[pb + P_EMITTER];
        bool is_active = (e != NO_INDEX) && ((emitter_u(e, E_FLAGS) & EF_PLAYING) != 0u);
        gStatus[player] = is_active ? 1u : 0u;
        return;
    }
    uint f = gPlayers[pb + P_FLAGS];
    if ((f & PF_PLAYING) != 0u)
    {
        bool playing = false;
        uint first_item = gPlayers[pb + P_FIRSTITEM];
        uint item_count = gPlayers[pb + P_ITEMCOUNT];
        for (uint k = 0u; k < item_count; ++k)
        {
            uint item = first_item + k;
            uint e = gItems[item * ITEM_DWORDS + I_EMITTER];
            if (e != NO_INDEX && (emitter_u(e, E_FLAGS) & EF_PLAYING) != 0u)
            {
                playing = true;
            }
            for (uint p = 0u; p < 3u; ++p)
            {
                uint pool = gItems[item * ITEM_DWORDS + I_POOLPLAY + p];
                if (pool == NO_INDEX)
                {
                    continue;
                }
                uint first = gPools[pool * POOL_DWORDS + PO_FIRST];
                uint n = gPools[pool * POOL_DWORDS + PO_COUNT];
                for (uint c = 0u; c < n; ++c)
                {
                    uint cf = emitter_u(first + c, E_FLAGS);
                    if ((cf & EF_INUSE) != 0u && ((cf & EF_PLAYING) != 0u))
                    {
                        playing = true;
                    }
                }
            }
        }
        if ((f & PF_DEFERRED) != 0u && !playing)
        {
            gPlayers[pb + P_FLAGS] = f & ~(PF_PLAYING | PF_DEFERRED);
        }
    }
    gStatus[player] = ((gPlayers[pb + P_FLAGS] & PF_PLAYING) != 0u) ? 1u : 0u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csParticleWrite(uint3 id : SV_DispatchThreadID)
{
    GpuXrayParticleUniforms u = gPartUni[0];
    if (id.x >= u.writeCount)
    {
        return;
    }
    uint base = id.x * 4u;
    uint buf = gFrameInputs[base + 0u];
    uint dword = gFrameInputs[base + 1u];
    uint val = gFrameInputs[base + 2u];
    if (buf == 0u)
    {
        gEmitters[dword] = val;
    }
    else if (buf == 1u)
    {
        gActionStates[dword] = val;
    }
    else if (buf == 2u)
    {
        gPlayers[dword] = val;
    }
    else if (buf == 3u)
    {
        gItems[dword] = val;
    }
    else if (buf == 4u)
    {
        gPools[dword] = val;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csParticlePlayer(uint3 id : SV_DispatchThreadID)
{
    GpuXrayParticleUniforms u = gPartUni[0];
    if (id.x >= u.commandCount)
    {
        return;
    }
    uint base = u.commandsOffset + id.x * 24u;
    uint player = gFrameInputs[base + 0u];
    uint ops = gFrameInputs[base + 1u];
    uint ms = gFrameInputs[base + 2u];
    FMatrix m;
    m.i = float3(asfloat(gFrameInputs[base + 4u]), asfloat(gFrameInputs[base + 5u]), asfloat(gFrameInputs[base + 6u]));
    m.j = float3(asfloat(gFrameInputs[base + 8u]), asfloat(gFrameInputs[base + 9u]), asfloat(gFrameInputs[base + 10u]));
    m.k = float3(asfloat(gFrameInputs[base + 12u]), asfloat(gFrameInputs[base + 13u]), asfloat(gFrameInputs[base + 14u]));
    m.c = float3(asfloat(gFrameInputs[base + 16u]), asfloat(gFrameInputs[base + 17u]), asfloat(gFrameInputs[base + 18u]));
    float3 vel = float3(asfloat(gFrameInputs[base + 20u]), asfloat(gFrameInputs[base + 21u]), asfloat(gFrameInputs[base + 22u]));
    player_command(player, ops, ms, m, vel);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csParticleFinish(uint3 id : SV_DispatchThreadID)
{
    GpuXrayParticleUniforms u = gPartUni[0];
    if (id.x >= u.playerListCount)
    {
        return;
    }
    uint player = gFrameInputs[u.playersOffset + id.x];
    player_finish(player);
}

// ============================================================================
// Particle Simulation Helpers (`EffectMainCS` & `EffectChildCS`)
// ============================================================================

struct FParticle
{
    float rot;
    float3 pos;
    float3 pos_b;
    float3 vel;
    float3 size;
    uint color;
    float age;
    uint frame;
    uint flags;
    uint child;
};

FParticle load_particle(uint slot)
{
    uint4 a = gParticles[slot * PARTICLE_VECS + 0u];
    uint4 b = gParticles[slot * PARTICLE_VECS + 1u];
    uint4 c = gParticles[slot * PARTICLE_VECS + 2u];
    uint4 d = gParticles[slot * PARTICLE_VECS + 3u];
    uint4 e = gParticles[slot * PARTICLE_VECS + 4u];
    FParticle p;
    p.pos = float3(asfloat(a.x), asfloat(a.y), asfloat(a.z));
    p.rot = asfloat(a.w);
    p.pos_b = float3(asfloat(b.x), asfloat(b.y), asfloat(b.z));
    p.age = asfloat(b.w);
    p.vel = float3(asfloat(c.x), asfloat(c.y), asfloat(c.z));
    p.color = c.w;
    p.size = float3(asfloat(d.x), asfloat(d.y), asfloat(d.z));
    p.frame = d.w & 0xFFFFu;
    p.flags = d.w >> 16u;
    p.child = e.x;
    return p;
}

void store_particle(uint slot, FParticle p)
{
    gParticles[slot * PARTICLE_VECS + 0u] = uint4(asuint(p.pos.x), asuint(p.pos.y), asuint(p.pos.z), asuint(p.rot));
    gParticles[slot * PARTICLE_VECS + 1u] = uint4(asuint(p.pos_b.x), asuint(p.pos_b.y), asuint(p.pos_b.z), asuint(p.age));
    gParticles[slot * PARTICLE_VECS + 2u] = uint4(asuint(p.vel.x), asuint(p.vel.y), asuint(p.vel.z), p.color);
    gParticles[slot * PARTICLE_VECS + 3u] = uint4(asuint(p.size.x), asuint(p.size.y), asuint(p.size.z), (p.frame & 0xFFFFu) | (p.flags << 16u));
    gParticles[slot * PARTICLE_VECS + 4u] = uint4(p.child, 0u, 0u, 0u);
}

void copy_particle(uint dst_slot, uint src_slot)
{
    for (uint k = 0u; k < PARTICLE_VECS; ++k)
    {
        gParticles[dst_slot * PARTICLE_VECS + k] = gParticles[src_slot * PARTICLE_VECS + k];
    }
}

struct FDomain
{
    uint kind;
    float3 p1;
    float3 p2;
    float3 u;
    float3 v;
    float r1;
    float r2;
    float r1_sqr;
    float r2_sqr;
};

FDomain load_domain(uint a, uint k)
{
    uint b = a * ACTION_VECS + 6u + k * 5u;
    uint4 v0 = g_action[b + 0u];
    uint4 v1 = g_action[b + 1u];
    uint4 v2 = g_action[b + 2u];
    uint4 v3 = g_action[b + 3u];
    uint4 v4 = g_action[b + 4u];
    FDomain d;
    d.kind = v0.w;
    d.p1 = float3(asfloat(v0.x), asfloat(v0.y), asfloat(v0.z));
    d.p2 = float3(asfloat(v1.x), asfloat(v1.y), asfloat(v1.z));
    d.r1 = asfloat(v1.w);
    d.u = float3(asfloat(v2.x), asfloat(v2.y), asfloat(v2.z));
    d.r2 = asfloat(v2.w);
    d.v = float3(asfloat(v3.x), asfloat(v3.y), asfloat(v3.z));
    d.r1_sqr = asfloat(v3.w);
    d.r2_sqr = asfloat(v4.x);
    return d;
}

void store_domain(uint a, uint k, FDomain d)
{
    uint b = a * ACTION_VECS + 6u + k * 5u;
    g_action[b + 0u] = uint4(asuint(d.p1.x), asuint(d.p1.y), asuint(d.p1.z), d.kind);
    g_action[b + 1u] = uint4(asuint(d.p2.x), asuint(d.p2.y), asuint(d.p2.z), asuint(d.r1));
    g_action[b + 2u] = uint4(asuint(d.u.x), asuint(d.u.y), asuint(d.u.z), asuint(d.r2));
    g_action[b + 3u] = uint4(asuint(d.v.x), asuint(d.v.y), asuint(d.v.z), asuint(d.r1_sqr));
    g_action[b + 4u] = uint4(asuint(d.r2_sqr), 0u, 0u, 0u);
}

uint action_kind(uint a)
{
    return g_action[a * ACTION_VECS].x;
}

uint action_flags(uint a)
{
    return g_action[a * ACTION_VECS].y;
}

uint action_u(uint a)
{
    return g_action[a * ACTION_VECS].z;
}

float action_f(uint a, uint idx)
{
    uint4 v = g_action[a * ACTION_VECS + 1u + idx / 4u];
    uint lane = idx % 4u;
    if (lane == 0u) return asfloat(v.x);
    if (lane == 1u) return asfloat(v.y);
    if (lane == 2u) return asfloat(v.z);
    return asfloat(v.w);
}

float3 action_vec(uint a, uint idx)
{
    uint4 v = g_action[a * ACTION_VECS + 3u + idx];
    return float3(asfloat(v.x), asfloat(v.y), asfloat(v.z));
}

void set_action_vec(uint a, uint idx, float3 v)
{
    g_action[a * ACTION_VECS + 3u + idx] = uint4(asuint(v.x), asuint(v.y), asuint(v.z), 0u);
}

float3 transform_tiny(FMatrix m, float3 p)
{
    return float3(
        p.x * m.i.x + p.y * m.j.x + p.z * m.k.x + m.c.x,
        p.x * m.i.y + p.y * m.j.y + p.z * m.k.y + m.c.y,
        p.x * m.i.z + p.y * m.j.z + p.z * m.k.z + m.c.z
    );
}

float3 transform_dir(FMatrix m, float3 p)
{
    return float3(
        p.x * m.i.x + p.y * m.j.x + p.z * m.k.x,
        p.x * m.i.y + p.y * m.j.y + p.z * m.k.y,
        p.x * m.i.z + p.y * m.j.z + p.z * m.k.z
    );
}

FDomain transform_domain(FDomain in_d, FMatrix m)
{
    FDomain out_d = in_d;
    if (in_d.kind == PD_BOX)
    {
        float3 e0 = m.i * (in_d.p2.x - in_d.p1.x);
        float3 e1 = m.j * (in_d.p2.y - in_d.p1.y);
        float3 e2 = m.k * (in_d.p2.z - in_d.p1.z);
        float3 mn = transform_tiny(m, in_d.p1);
        float3 mx = mn;
        if ((asuint(e0.x) >> 31u) != 0u) mn.x += e0.x; else mx.x += e0.x;
        if ((asuint(e0.y) >> 31u) != 0u) mn.y += e0.y; else mx.y += e0.y;
        if ((asuint(e0.z) >> 31u) != 0u) mn.z += e0.z; else mx.z += e0.z;
        if ((asuint(e1.x) >> 31u) != 0u) mn.x += e1.x; else mx.x += e1.x;
        if ((asuint(e1.y) >> 31u) != 0u) mn.y += e1.y; else mx.y += e1.y;
        if ((asuint(e1.z) >> 31u) != 0u) mn.z += e1.z; else mx.z += e1.z;
        if ((asuint(e2.x) >> 31u) != 0u) mn.x += e2.x; else mx.x += e2.x;
        if ((asuint(e2.y) >> 31u) != 0u) mn.y += e2.y; else mx.y += e2.y;
        if ((asuint(e2.z) >> 31u) != 0u) mn.z += e2.z; else mx.z += e2.z;
        out_d.p1 = mn;
        out_d.p2 = mx;
    }
    else if (in_d.kind == PD_PLANE)
    {
        out_d.p1 = transform_tiny(m, in_d.p1);
        out_d.p2 = transform_dir(m, in_d.p2);
        out_d.r1 = -dot3(out_d.p1, out_d.p2);
    }
    else if (in_d.kind == PD_SPHERE || in_d.kind == PD_BLOB || in_d.kind == PD_POINT)
    {
        out_d.p1 = transform_tiny(m, in_d.p1);
    }
    else if (in_d.kind == PD_LINE)
    {
        out_d.p1 = transform_tiny(m, in_d.p1);
        out_d.p2 = transform_dir(m, in_d.p2);
    }
    else if (in_d.kind == PD_CYLINDER || in_d.kind == PD_CONE || in_d.kind == PD_RECTANGLE
        || in_d.kind == PD_TRIANGLE || in_d.kind == PD_DISC)
    {
        out_d.p1 = transform_tiny(m, in_d.p1);
        out_d.p2 = transform_dir(m, in_d.p2);
        out_d.u = transform_dir(m, in_d.u);
        out_d.v = transform_dir(m, in_d.v);
    }
    return out_d;
}

FDomain transform_domain_dir(FDomain in_d, FMatrix m)
{
    FMatrix rot = m;
    rot.c = float3(0.0, 0.0, 0.0);
    return transform_domain(in_d, rot);
}

float n_rand(float sigma, inout FRandom r)
{
    if (sigma == 0.0)
    {
        return 0.0;
    }
    float y = 0.0;
    for (int guard = 0; guard < 64; ++guard)
    {
        y = -log(max(rand_f(r), 1e-7));
        if (rand_f(r) <= exp(-((y - 1.0) * (y - 1.0)) * 0.5))
        {
            break;
        }
    }
    if ((rand_i(r) & 1) != 0)
    {
        return y * sigma * (1.0 / 0.7975);
    }
    return -y * sigma * (1.0 / 0.7975);
}

float3 generate_domain(FDomain d, inout FRandom r)
{
    float3 pos = float3(0.0, 0.0, 0.0);
    if (d.kind == PD_POINT || d.kind == PD_PLANE)
    {
        pos = d.p1;
    }
    else if (d.kind == PD_LINE)
    {
        float u = rand_f(r);
        pos = d.p1 + d.p2 * u;
    }
    else if (d.kind == PD_BOX)
    {
        float rx = rand_f(r);
        float ry = rand_f(r);
        float rz = rand_f(r);
        pos.x = d.p1.x + (d.p2.x - d.p1.x) * rx;
        pos.y = d.p1.y + (d.p2.y - d.p1.y) * ry;
        pos.z = d.p1.z + (d.p2.z - d.p1.z) * rz;
    }
    else if (d.kind == PD_TRIANGLE)
    {
        float r1 = rand_f(r);
        float r2 = rand_f(r);
        if (r1 + r2 < 1.0)
        {
            pos = d.p1 + d.u * r1 + d.v * r2;
        }
        else
        {
            pos = d.p1 + d.u * (1.0 - r1) + d.v * (1.0 - r2);
        }
    }
    else if (d.kind == PD_RECTANGLE)
    {
        float a = rand_f(r);
        float b = rand_f(r);
        pos = d.p1 + d.u * a + d.v * b;
    }
    else if (d.kind == PD_SPHERE)
    {
        float c = rand_f(r);
        float b = rand_f(r);
        float a = rand_f(r);
        pos = normalize_safe(float3(a - 0.5, b - 0.5, c - 0.5));
        if (d.r1 == d.r2)
        {
            pos = d.p1 + pos * d.r1;
        }
        else
        {
            float u = rand_f(r);
            pos = d.p1 + pos * (d.r2 + u * (d.r1 - d.r2));
        }
    }
    else if (d.kind == PD_CYLINDER || d.kind == PD_CONE)
    {
        float dist = rand_f(r);
        float theta = rand_f(r) * 6.283185307179586;
        float rad = d.r2 + rand_f(r) * (d.r1 - d.r2);
        float x = rad * cos(theta);
        float y = rad * sin(theta);
        if (d.kind == PD_CONE)
        {
            x *= dist;
            y *= dist;
        }
        pos = d.p1 + d.p2 * dist + d.u * x + d.v * y;
    }
    else if (d.kind == PD_BLOB)
    {
        float nx = n_rand(d.r1, r);
        float ny = n_rand(d.r1, r);
        float nz = n_rand(d.r1, r);
        pos = float3(d.p1.x + nx, d.p1.y + ny, d.p1.z + nz);
    }
    else if (d.kind == PD_DISC)
    {
        float theta = rand_f(r) * 6.283185307179586;
        float rad = d.r2 + rand_f(r) * (d.r1 - d.r2);
        float x = rad * cos(theta);
        float y = rad * sin(theta);
        pos = d.p1 + d.u * x + d.v * y;
    }
    return pos;
}

bool within_domain(FDomain d, float3 pos, inout FRandom r)
{
    if (d.kind == PD_BOX)
    {
        return !(pos.x < d.p1.x || pos.x > d.p2.x || pos.y < d.p1.y || pos.y > d.p2.y
            || pos.z < d.p1.z || pos.z > d.p2.z);
    }
    if (d.kind == PD_PLANE)
    {
        return dot3(pos, d.p2) >= -d.r1;
    }
    if (d.kind == PD_SPHERE)
    {
        float r_sqr = length2(pos - d.p1);
        return r_sqr <= d.r1_sqr && r_sqr >= d.r2_sqr;
    }
    if (d.kind == PD_CYLINDER || d.kind == PD_CONE)
    {
        float3 x = pos - d.p1;
        float dist = dot3(d.p2, x) * d.r2_sqr;
        if (dist < 0.0 || dist > 1.0)
        {
            return false;
        }
        float3 x_rad = x - d.p2 * dist;
        float r_sqr = length2(x_rad);
        if (d.kind == PD_CONE)
        {
            return r_sqr <= (dist * d.r1) * (dist * d.r1) && r_sqr >= (dist * d.r2) * (dist * d.r2);
        }
        return r_sqr <= d.r1_sqr && r_sqr >= d.r2 * d.r2;
    }
    if (d.kind == PD_BLOB)
    {
        float3 x = pos - d.p1;
        float gx = exp(length2(x) * d.r2_sqr) * d.r2;
        return rand_f(r) < gx;
    }
    return false;
}

int noise_perm(int idx)
{
    return int(gStaticTables[gPartUni[0].noisePermOffset + uint(idx)]);
}

float3 noise_grad(int idx)
{
    uint base = gPartUni[0].noiseGradOffset + uint(idx) * 4u;
    return float3(
        asfloat(gStaticTables[base + 0u]),
        asfloat(gStaticTables[base + 1u]),
        asfloat(gStaticTables[base + 2u])
    );
}

float noise3(float3 vec_in)
{
    float tx = vec_in.x + 10000.0;
    int ttx = int(tx);
    int bx0 = ttx & 255;
    int bx1 = (bx0 + 1) & 255;
    float rx0 = tx - float(ttx);
    float rx1 = rx0 - 1.0;

    float ty = vec_in.y + 10000.0;
    int tty = int(ty);
    int by0 = tty & 255;
    int by1 = (by0 + 1) & 255;
    float ry0 = ty - float(tty);
    float ry1 = ry0 - 1.0;

    float tz = vec_in.z + 10000.0;
    int ttz = int(tz);
    int bz0 = ttz & 255;
    int bz1 = (bz0 + 1) & 255;
    float rz0 = tz - float(ttz);
    float rz1 = rz0 - 1.0;

    int i = noise_perm(bx0);
    int j = noise_perm(bx1);
    int b00 = noise_perm(i + by0);
    int b10 = noise_perm(j + by0);
    int b01 = noise_perm(i + by1);
    int b11 = noise_perm(j + by1);

    float sx = rx0 * rx0 * (3.0 - 2.0 * rx0);
    float sy = ry0 * ry0 * (3.0 - 2.0 * ry0);
    float sz = rz0 * rz0 * (3.0 - 2.0 * rz0);

    float3 q = noise_grad(b00 + bz0);
    float u = rx0 * q.x + ry0 * q.y + rz0 * q.z;
    q = noise_grad(b10 + bz0);
    float v = rx1 * q.x + ry0 * q.y + rz0 * q.z;
    float a = u + sx * (v - u);

    q = noise_grad(b01 + bz0);
    u = rx0 * q.x + ry1 * q.y + rz0 * q.z;
    q = noise_grad(b11 + bz0);
    v = rx1 * q.x + ry1 * q.y + rz0 * q.z;
    float b = u + sx * (v - u);
    float c = a + sy * (b - a);

    q = noise_grad(b00 + bz1);
    u = rx0 * q.x + ry0 * q.y + rz1 * q.z;
    q = noise_grad(b10 + bz1);
    v = rx1 * q.x + ry0 * q.y + rz1 * q.z;
    a = u + sx * (v - u);

    q = noise_grad(b01 + bz1);
    u = rx0 * q.x + ry1 * q.y + rz1 * q.z;
    q = noise_grad(b11 + bz1);
    v = rx1 * q.x + ry1 * q.y + rz1 * q.z;
    b = u + sx * (v - u);
    float d = a + sy * (b - a);

    return 1.5 * (c + sz * (d - c));
}

float fractal_sum3(float3 v, float freq_in, int octaves)
{
    float sum = 0.0;
    float boost = freq_in;
    float freq = freq_in;
    float3 w = v * freq;
    for (int i = 0; i < octaves; ++i)
    {
        sum += noise3(w) / freq;
        freq *= 2.059;
        w = v * freq;
    }
    return sum * boost;
}

uint start_child(uint pool, FParticle m, uint kind, uint index, bool related, bool rewind)
{
    if (pool == NO_INDEX)
    {
        return NO_INDEX;
    }
    uint first = gPools[pool * POOL_DWORDS + PO_FIRST];
    uint n = gPools[pool * POOL_DWORDS + PO_COUNT];
    uint e = NO_INDEX;
    for (uint c = 0u; c < n; ++c)
    {
        if ((emitter_u(first + c, E_FLAGS) & EF_INUSE) == 0u)
        {
            e = first + c;
            break;
        }
    }
    if (e == NO_INDEX)
    {
        return NO_INDEX;
    }
    uint d = emitter_u(e, E_DEF);
    uint a_first = def_u(d, D_ACTIONFIRST);
    uint a_n = def_u(d, D_ACTIONCOUNT);
    uint astate = emitter_u(e, E_ACTIONSTATE);
    for (uint a = 0u; a < a_n; ++a)
    {
        uint4 h = load_table_action_vec((a_first + a) * ACTION_VECS);
        uint4 f0 = load_table_action_vec((a_first + a) * ACTION_VECS + 1u);
        uint t = h.x;
        uint init_state = 0u;
        if (t == PA_RESTORE) init_state = f0.x;
        else if (t == PA_EXPLOSION) init_state = f0.w;
        gActionStates[astate + a * 2u] = init_state;
        gActionStates[astate + a * 2u + 1u] = (h.y >> 30u) & 1u;
    }
    set_emitter_u(e, E_COUNT, 0u);
    set_emitter_u(e, E_MEMDT, 0u);
    float init_elapsed = ((def_u(d, D_FLAGS) & DF_TIME_LIMIT) != 0u) ? def_f(d, D_TIMELIMIT) : 0.0;
    set_emitter_f(e, E_ELAPSED, init_elapsed);
    set_emitter_u(e, E_SEED, child_seed(g_seed, g_step, kind, index));
    set_emitter_u(e, E_STEP, 0u);
    uint cflags = EF_CHILD | EF_INUSE | (related ? EF_RELATED : 0u) | (rewind ? EF_REWIND : 0u);
    set_emitter_u(e, E_FLAGS, cflags);
    set_emitter_u(e, E_REGION, g_region);
    play_emitter_common(e);
    float3 vel = div_v(m.pos - m.pos_b, FDT_STEP);
    set_emitter_f(e, E_M + 0u, 1.0);
    set_emitter_f(e, E_M + 1u, 0.0);
    set_emitter_f(e, E_M + 2u, 0.0);
    set_emitter_f(e, E_M + 4u, 0.0);
    set_emitter_f(e, E_M + 5u, 1.0);
    set_emitter_f(e, E_M + 6u, 0.0);
    set_emitter_f(e, E_M + 8u, 0.0);
    set_emitter_f(e, E_M + 9u, 0.0);
    set_emitter_f(e, E_M + 10u, 1.0);
    set_emitter_f(e, E_M + 12u, m.pos.x);
    set_emitter_f(e, E_M + 13u, m.pos.y);
    set_emitter_f(e, E_M + 14u, m.pos.z);
    set_emitter_f(e, E_VEL + 0u, vel.x);
    set_emitter_f(e, E_VEL + 1u, vel.y);
    set_emitter_f(e, E_VEL + 2u, vel.z);
    return e;
}

void on_birth(uint index)
{
    if (g_item == NO_INDEX)
    {
        return;
    }
    uint iflags = gItems[g_item * ITEM_DWORDS + I_FLAGS];
    FParticle m = load_particle(g_slot + index);
    if ((iflags & IF_ON_BIRTH_CHILD) != 0u)
    {
        start_child(gItems[g_item * ITEM_DWORDS + I_POOLBIRTH], m, 0u, index, false, false);
    }
    if ((iflags & IF_ON_PLAY_CHILD) != 0u)
    {
        m.child = start_child(
            gItems[g_item * ITEM_DWORDS + I_POOLPLAY],
            m,
            1u,
            index,
            true,
            (iflags & IF_ON_PLAY_REWIND) != 0u
        );
        store_particle(g_slot + index, m);
    }
}

void on_dead(uint index)
{
    if (g_item == NO_INDEX)
    {
        return;
    }
    uint iflags = gItems[g_item * ITEM_DWORDS + I_FLAGS];
    FParticle m = load_particle(g_slot + index);
    if ((iflags & IF_ON_PLAY_CHILD) != 0u && m.child != NO_INDEX)
    {
        set_emitter_u(m.child, E_FLAGS, emitter_u(m.child, E_FLAGS) & ~(EF_RELATED | EF_REWIND));
        stop_emitter_common(m.child, true);
    }
    if ((iflags & IF_ON_DEAD_CHILD) != 0u)
    {
        start_child(gItems[g_item * ITEM_DWORDS + I_POOLDEAD], m, 2u, index, false, false);
    }
}

void remove_particle(uint index)
{
    if (g_count == 0u)
    {
        return;
    }
    on_dead(index);
    g_count -= 1u;
    if (index != g_count)
    {
        copy_particle(g_slot + index, g_slot + g_count);
    }
}

void mark_kill(uint i)
{
    uint prev;
    InterlockedOr(g_kill[i >> 5u], 1u << (i & 31u), prev);
}

struct RayHit
{
    bool found;
    float range;
    float3 normal;
};

RayHit ray_pick(uint region, float3 start, float3 dir, float range)
{
    RayHit outHit;
    outHit.found = false;
    outHit.range = range;
    outHit.normal = float3(0.0, 1.0, 0.0);
    if (region == NO_INDEX)
    {
        return outHit;
    }
    GpuXrayParticleUniforms u = gPartUni[0];
    uint reg_base = region * 8u;
    float min_x = asfloat(gCollisionTables[reg_base + 0u]);
    float min_z = asfloat(gCollisionTables[reg_base + 1u]);
    float cell_size = asfloat(gCollisionTables[reg_base + 2u]);
    int dim_x = int(gCollisionTables[reg_base + 3u]);
    int dim_z = int(gCollisionTables[reg_base + 4u]);
    uint cell_first = gCollisionTables[reg_base + 5u];
    if (dim_x <= 0 || dim_z <= 0 || cell_size <= 0.0)
    {
        return outHit;
    }
    float3 end = start + dir * range;
    int x0 = max(0, int(floor((min(start.x, end.x) - min_x) / cell_size)));
    int x1 = min(dim_x - 1, int(floor((max(start.x, end.x) - min_x) / cell_size)));
    int z0 = max(0, int(floor((min(start.z, end.z) - min_z) / cell_size)));
    int z1 = min(dim_z - 1, int(floor((max(start.z, end.z) - min_z) / cell_size)));
    float3 h0 = float3(0.0, 0.0, 0.0);
    float3 h1 = float3(0.0, 0.0, 0.0);
    float3 h2 = float3(0.0, 0.0, 0.0);
    for (int z = z0; z <= z1; ++z)
    {
        for (int x = x0; x <= x1; ++x)
        {
            uint cell_idx = u.cellsOffset + (cell_first + uint(z * dim_x + x)) * 2u;
            uint tri_start = gCollisionTables[cell_idx + 0u];
            uint tri_count = gCollisionTables[cell_idx + 1u];
            for (uint k = 0u; k < tri_count; ++k)
            {
                uint tri = gCollisionTables[u.cellTrisOffset + tri_start + k];
                uint v_base = u.trisOffset + tri * 12u;
                float3 p0 = float3(asfloat(gCollisionTables[v_base + 0u]), asfloat(gCollisionTables[v_base + 1u]), asfloat(gCollisionTables[v_base + 2u]));
                float3 p1 = float3(asfloat(gCollisionTables[v_base + 4u]), asfloat(gCollisionTables[v_base + 5u]), asfloat(gCollisionTables[v_base + 6u]));
                float3 p2 = float3(asfloat(gCollisionTables[v_base + 8u]), asfloat(gCollisionTables[v_base + 9u]), asfloat(gCollisionTables[v_base + 10u]));
                float3 edge1 = p1 - p0;
                float3 edge2 = p2 - p0;
                float3 pvec = cross3(dir, edge2);
                float det = dot3(edge1, pvec);
                if (det < P_EPS)
                {
                    continue;
                }
                float3 tvec = start - p0;
                float bu = dot3(tvec, pvec);
                if (bu < 0.0 || bu > det)
                {
                    continue;
                }
                float3 qvec = cross3(tvec, edge1);
                float bv = dot3(dir, qvec);
                if (bv < 0.0 || bu + bv > det)
                {
                    continue;
                }
                float r = dot3(edge2, qvec) * (1.0 / det);
                if (r <= 0.0 || r > outHit.range || (outHit.found && !(r < outHit.range)))
                {
                    continue;
                }
                outHit.range = r;
                h0 = p0;
                h1 = p1;
                h2 = p2;
                outHit.found = true;
            }
        }
    }
    if (outHit.found)
    {
        outHit.normal = normalize_safe(cross3(h1 - h0, h2 - h1));
    }
    return outHit;
}

void collide_particles(uint t, float dt)
{
    uint df = def_flags();
    bool does_collide = (df & DF_COLLISION) != 0u;
    float friction = def_f(g_def, D_FRICTION);
    float resilience = def_f(g_def, D_RESILIENCE);
    float cutoff = def_f(g_def, D_CUTOFF);
    bool delete_on_hit = (df & DF_COLLISION_DEL) != 0u;
    uint count = g_count;
    if (does_collide && delete_on_hit)
    {
        for (uint w = t; w < KILL_WORDS; w += THREADS)
        {
            g_kill[w] = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (does_collide)
    {
        for (uint i = t; i < count; i += THREADS)
        {
            FParticle m = load_particle(g_slot + i);
            int pick_count = 0;
            bool kill = false;
            [loop]
            for (int iter = 0; iter < 2; ++iter)
            {
                bool pick_needed = false;
                float3 dir = m.pos - m.pos_b;
                float dist = len_v(dir);
                if (dist >= P_EPS)
                {
                    dir = div_v(dir, dist);
                    RayHit hit = ray_pick(g_region, m.pos_b, dir, dist);
                    if (hit.found)
                    {
                        pick_count += 1;
                        if (delete_on_hit)
                        {
                            kill = true;
                        }
                        else
                        {
                            float n_mag = dot3(m.vel, hit.normal);
                            float3 vn = hit.normal * n_mag;
                            float3 vt = m.vel - vn;
                            if (length2(vt) <= cutoff)
                            {
                                m.vel = vt - vn * resilience;
                            }
                            else
                            {
                                m.vel = vt * friction - vn * resilience;
                            }
                            m.pos = m.pos_b + m.vel * dt;
                            pick_needed = true;
                        }
                    }
                }
                else
                {
                    m.pos = m.pos_b;
                }
                if (!(pick_needed && pick_count < 2))
                {
                    break;
                }
            }
            if (kill)
            {
                mark_kill(i);
            }
            else
            {
                store_particle(g_slot + i, m);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0u && does_collide && delete_on_hit)
    {
        for (int i = int(count) - 1; i >= 0; --i)
        {
            uint ui = uint(i);
            if (((g_kill[ui >> 5u] >> (ui & 31u)) & 1u) != 0u)
            {
                remove_particle(ui);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

FParticle avoid_action(uint a, float dt, FParticle m)
{
    FDomain position = load_domain(a, 0u);
    float look_ahead = action_f(a, 0u);
    float magnitude = action_f(a, 1u);
    float epsilon = action_f(a, 2u);
    float mag_dt = magnitude * dt;
    FParticle outP = m;
    if (position.kind == PD_PLANE)
    {
        float dist = dot3(m.pos, position.p2) + position.r1;
        if (look_ahead < P_MAXFLOAT && !(dist < look_ahead))
        {
            return outP;
        }
        float vm = len_v(m.vel);
        if (vm <= 1e-7)
        {
            return outP;
        }
        float3 vn = div_r(m.vel, vm);
        float3 tmp = position.p2 * (mag_dt / max(dist * dist + epsilon, 1e-6)) + vn;
        float tmpLen = len_v(tmp);
        outP.vel = (tmpLen > 1e-7) ? (tmp * (vm / tmpLen)) : m.vel;
    }
    else if (position.kind == PD_RECTANGLE || position.kind == PD_TRIANGLE)
    {
        float3 u = position.u;
        float3 v = position.v;
        float3 un = div_r(u, position.r1_sqr);
        float3 vn = div_r(v, position.r2_sqr);
        float3 fn_v = normalize_safe(v - u);
        float wx = u.y * v.z - u.z * v.y;
        float wy = u.z * v.x - u.x * v.z;
        float wz = u.x * v.y - u.y * v.x;
        float rawDet = wz * u.x * v.y - wz * u.y * v.x - u.z * wx * v.y - u.x * v.z * wy + v.z * wx * u.y + u.z * v.x * wy;
        if (abs(rawDet) <= 1e-7)
        {
            return outP;
        }
        float det = 1.0 / rawDet;
        float3 s1 = float3(v.y * wz - v.z * wy, v.z * wx - v.x * wz, v.x * wy - v.y * wx) * det;
        float3 s2 = float3(u.y * wz - u.z * wy, u.z * wx - u.x * wz, u.x * wy - u.y * wx) * -det;
        float3 pnext = m.pos + m.vel * dt * look_ahead;
        float distold = dot3(m.pos, position.p2) + position.r1;
        float distnew = dot3(pnext, position.p2) + position.r1;
        if (distold * distnew >= 0.0)
        {
            return outP;
        }
        float nv = dot3(position.p2, m.vel);
        if (abs(nv) <= 1e-7)
        {
            return outP;
        }
        float hit_t = -distold / nv;
        float3 phit = m.pos + m.vel * hit_t;
        float3 offset = phit - position.p1;
        float upos = dot3(offset, s1);
        float vpos = dot3(offset, s2);
        float3 s = float3(0.0, 0.0, 0.0);
        if (position.kind == PD_RECTANGLE)
        {
            if (upos < 0.0 || vpos < 0.0 || upos > 1.0 || vpos > 1.0)
            {
                return outP;
            }
            float3 uofs = un * dot3(un, offset) - offset;
            float udist_sqr = length2(uofs);
            float3 vofs = vn * dot3(vn, offset) - offset;
            float vdist_sqr = length2(vofs);
            float3 foffset = (u + v) - offset;
            float3 fofs = un * dot3(un, foffset) - foffset;
            float fdist_sqr = length2(fofs);
            if (udist_sqr <= vdist_sqr && udist_sqr <= fdist_sqr) s = uofs;
            else if (vdist_sqr <= fdist_sqr) s = vofs;
            else s = fofs;
        }
        else
        {
            if (upos < 0.0 || vpos < 0.0 || (upos + vpos) > 1.0)
            {
                return outP;
            }
            float3 uofs = un * dot3(un, offset) - offset;
            float udist_sqr = length2(uofs);
            float3 vofs = vn * dot3(vn, offset) - offset;
            float vdist_sqr = length2(vofs);
            float3 foffset = offset - u;
            float3 fofs = fn_v * dot3(fn_v, foffset) - foffset;
            float fdist_sqr = length2(fofs);
            if (udist_sqr <= vdist_sqr && udist_sqr <= fdist_sqr) s = uofs;
            else if (vdist_sqr <= fdist_sqr) s = vofs;
            else s = fofs;
        }
        s = normalize_safe(s);
        float vm = len_v(m.vel);
        if (vm <= 1e-7)
        {
            return outP;
        }
        float3 vn_vel = div_r(m.vel, vm);
        float3 tmp = s * (mag_dt / max(hit_t * hit_t + epsilon, 1e-6)) + vn_vel;
        float tmpLen = len_v(tmp);
        outP.vel = (tmpLen > 1e-7) ? (tmp * (vm / tmpLen)) : m.vel;
    }
    else if (position.kind == PD_DISC)
    {
        float r1_sqr = position.r1 * position.r1;
        float r2_sqr = position.r2 * position.r2;
        float3 pnext = m.pos + m.vel * dt * look_ahead;
        float distold = dot3(m.pos, position.p2) + position.r1_sqr;
        float distnew = dot3(pnext, position.p2) + position.r1_sqr;
        if (distold * distnew >= 0.0)
        {
            return outP;
        }
        float nv = dot3(position.p2, m.vel);
        if (abs(nv) <= 1e-7)
        {
            return outP;
        }
        float hit_t = -distold / nv;
        float3 phit = m.pos + m.vel * hit_t;
        float3 offset = phit - position.p1;
        float rad = length2(offset);
        if (rad > r1_sqr || rad < r2_sqr)
        {
            return outP;
        }
        float3 s = normalize_safe(offset);
        float vm = len_v(m.vel);
        if (vm <= 1e-7)
        {
            return outP;
        }
        float3 vn = div_r(m.vel, vm);
        float3 tmp = s * (mag_dt / max(hit_t * hit_t + epsilon, 1e-6)) + vn;
        float tmpLen = len_v(tmp);
        outP.vel = (tmpLen > 1e-7) ? (tmp * (vm / tmpLen)) : m.vel;
    }
    else if (position.kind == PD_SPHERE)
    {
        float r_sqr = position.r1 * position.r1;
        float vm = len_v(m.vel);
        if (vm <= 1e-7)
        {
            return outP;
        }
        float3 vn = div_r(m.vel, vm);
        float3 l = position.p1 - m.pos;
        float v = dot3(l, vn);
        float disc = r_sqr - dot3(l, l) + v * v;
        if (disc < 0.0)
        {
            return outP;
        }
        float hit_t = v - sqrt(disc);
        if (hit_t < 0.0 || hit_t > vm * look_ahead)
        {
            return outP;
        }
        float3 c = normalize_safe(cross3(vn, l));
        float3 s = cross3(vn, c);
        float3 tmp = s * (mag_dt / max(hit_t * hit_t + epsilon, 1e-6)) + vn;
        float tmpLen = len_v(tmp);
        outP.vel = (tmpLen > 1e-7) ? (tmp * (vm / tmpLen)) : m.vel;
    }
    return outP;
}

float3 bounce_respond(float3 vel, float3 vn, float one_minus_friction, float resilience, float cutoff_sqr)
{
    float3 vt = vel - vn;
    if (length2(vt) <= cutoff_sqr)
    {
        return vt - vn * resilience;
    }
    return vt * one_minus_friction - vn * resilience;
}

FParticle bounce_action(uint a, float dt, FParticle m_in, uint idx)
{
    FParticle m = m_in;
    FDomain position = load_domain(a, 0u);
    float one_minus_friction = action_f(a, 0u);
    float resilience = action_f(a, 1u);
    float cutoff_sqr = action_f(a, 2u);
    if (position.kind == PD_TRIANGLE || position.kind == PD_RECTANGLE)
    {
        float3 u = position.u;
        float3 v = position.v;
        float wx = u.y * v.z - u.z * v.y;
        float wy = u.z * v.x - u.x * v.z;
        float wz = u.x * v.y - u.y * v.x;
        float rawDet = wz * u.x * v.y - wz * u.y * v.x - u.z * wx * v.y - u.x * v.z * wy + v.z * wx * u.y + u.z * v.x * wy;
        if (abs(rawDet) <= 1e-7)
        {
            return m;
        }
        float det = 1.0 / rawDet;
        float3 s1 = float3(v.y * wz - v.z * wy, v.z * wx - v.x * wz, v.x * wy - v.y * wx) * det;
        float3 s2 = float3(u.y * wz - u.z * wy, u.z * wx - u.x * wz, u.x * wy - u.y * wx) * -det;
        float3 pnext = m.pos + m.vel * dt;
        float distold = dot3(m.pos, position.p2) + position.r1;
        float distnew = dot3(pnext, position.p2) + position.r1;
        if (distold * distnew >= 0.0)
        {
            return m;
        }
        float nv = dot3(position.p2, m.vel);
        if (abs(nv) <= 1e-7)
        {
            return m;
        }
        float hit_t = -distold / nv;
        float3 phit = m.pos + m.vel * hit_t;
        float3 offset = phit - position.p1;
        float upos = dot3(offset, s1);
        float vpos = dot3(offset, s2);
        bool outside = (position.kind == PD_TRIANGLE)
            ? (upos < 0.0 || vpos < 0.0 || (upos + vpos) > 1.0)
            : (upos < 0.0 || upos > 1.0 || vpos < 0.0 || vpos > 1.0);
        if (outside)
        {
            return m;
        }
        float n_mag = (position.kind == PD_TRIANGLE) ? nv : dot3(m.vel, position.p2);
        m.vel = bounce_respond(m.vel, position.p2 * n_mag, one_minus_friction, resilience, cutoff_sqr);
    }
    else if (position.kind == PD_DISC)
    {
        float r1_sqr = position.r1 * position.r1;
        float r2_sqr = position.r2 * position.r2;
        float3 pnext = m.pos + m.vel * dt;
        float distold = dot3(m.pos, position.p2) + position.r1_sqr;
        float distnew = dot3(pnext, position.p2) + position.r1_sqr;
        if (distold * distnew >= 0.0)
        {
            return m;
        }
        float nv = dot3(position.p2, m.vel);
        if (abs(nv) <= 1e-7)
        {
            return m;
        }
        float hit_t = -distold / nv;
        float3 phit = m.pos + m.vel * hit_t;
        float3 offset = phit - position.p1;
        float rad = length2(offset);
        if (rad > r1_sqr || rad < r2_sqr)
        {
            return m;
        }
        m.vel = bounce_respond(m.vel, position.p2 * nv, one_minus_friction, resilience, cutoff_sqr);
    }
    else if (position.kind == PD_PLANE)
    {
        float3 pnext = m.pos + m.vel * dt;
        float distold = dot3(m.pos, position.p2) + position.r1;
        float distnew = dot3(pnext, position.p2) + position.r1;
        if (distold * distnew >= 0.0)
        {
            return m;
        }
        float n_mag = dot3(m.vel, position.p2);
        m.vel = bounce_respond(m.vel, position.p2 * n_mag, one_minus_friction, resilience, cutoff_sqr);
    }
    else if (position.kind == PD_SPHERE)
    {
        FRandom r = make_random(g_seed, g_step, a, idx);
        float3 pnext = m.pos + m.vel * dt;
        if (within_domain(position, pnext, r))
        {
            bool p_inside = within_domain(position, m.pos, r);
            float3 n = normalize_safe(m.pos - position.p1);
            float n_mag = dot3(m.vel, n);
            float3 vn = n * n_mag;
            float3 vt = m.vel - vn;
            if (p_inside)
            {
                if (n_mag < 0.0)
                {
                    m.vel = vt - vn;
                }
            }
            else if (length2(vt) <= cutoff_sqr)
            {
                m.vel = vt - vn * resilience;
            }
            else
            {
                m.vel = vt * one_minus_friction - vn * resilience;
            }
        }
    }
    return m;
}

struct StepResult
{
    FParticle p;
    bool kill;
};

StepResult execute_particle(uint a, uint kind, float dt, uint idx, FParticle m_in)
{
    FParticle m = m_in;
    bool kill = false;
    float mag_dt = action_f(a, 0u) * dt;
    float epsilon = action_f(a, 1u);
    float max_radius_sqr = action_f(a, 2u) * action_f(a, 2u);
    if (kind == PA_AVOID)
    {
        m = avoid_action(a, dt, m);
    }
    else if (kind == PA_BOUNCE)
    {
        m = bounce_action(a, dt, m, idx);
    }
    else if (kind == PA_COPY_VERTEXB)
    {
        if (action_u(a) != 0u)
        {
            m.pos_b = m.pos;
        }
    }
    else if (kind == PA_DAMPING)
    {
        float3 damp = action_vec(a, 0u);
        float3 scale = float3(
            1.0 - (1.0 - damp.x) * dt,
            1.0 - (1.0 - damp.y) * dt,
            1.0 - (1.0 - damp.z) * dt
        );
        float v_sqr = length2(m.vel);
        if (v_sqr >= action_f(a, 0u) && v_sqr <= action_f(a, 1u))
        {
            m.vel *= scale;
        }
    }
    else if (kind == PA_EXPLOSION)
    {
        float radius = action_f(a, 0u) * g_state[a];
        float magnitude_dt = action_f(a, 1u) * dt;
        float sigma = max(abs(action_f(a, 2u)), 1e-5);
        float one_over_sigma = 1.0 / sigma;
        float in_exp = -0.5 * (one_over_sigma * one_over_sigma);
        float out_exp = ONE_OVER_SQRT_2PI * one_over_sigma;
        float3 dir = m.pos - action_vec(a, 0u);
        float dist_sqr = length2(dir);
        float dist = sqrt(dist_sqr);
        float dist_wave_sqr = (radius - dist) * (radius - dist);
        float gd = exp(dist_wave_sqr * in_exp) * out_exp;
        float denom = (dist + P_EPS) * max(dist_sqr + action_f(a, 4u), 1e-6);
        m.vel += dir * (gd * magnitude_dt / denom);
    }
    else if (kind == PA_FOLLOW)
    {
        if (idx + 1u < g_count)
        {
            FParticle next_p = load_particle(g_slot + idx + 1u);
            float3 to_him = next_p.pos - m.pos;
            float l = length2(to_him);
            if (l > 1e-10 && !(max_radius_sqr < P_MAXFLOAT && !(l < max_radius_sqr)))
            {
                float denom = max(sqrt(l) * (l + epsilon), 1e-6);
                m.vel += to_him * (mag_dt / denom);
            }
        }
    }
    else if (kind == PA_GRAVITY)
    {
        m.vel += action_vec(a, 0u) * dt;
    }
    else if (kind == PA_JET)
    {
        float3 dir = m.pos - action_vec(a, 0u);
        float r_sqr = length2(dir);
        if (!(max_radius_sqr < P_MAXFLOAT && !(r_sqr < max_radius_sqr)))
        {
            FRandom r = make_random(g_seed, g_step, a, idx);
            float3 accel = generate_domain(load_domain(a, 0u), r);
            m.vel += accel * (mag_dt / max(r_sqr + epsilon, 1e-6));
        }
    }
    else if (kind == PA_KILL_OLD)
    {
        kill = !((m.age < action_f(a, 0u)) != (action_u(a) != 0u));
    }
    else if (kind == PA_MOVE)
    {
        m.age += dt;
        m.pos_b = m.pos;
        m.pos += m.vel * dt;
    }
    else if (kind == PA_ORBIT_LINE)
    {
        float3 axis = action_vec(a, 1u);
        float3 f = m.pos - action_vec(a, 0u);
        float3 w = axis * dot3(f, axis);
        float3 into = w - f;
        float r_sqr = length2(into);
        if (!(max_radius_sqr < P_MAXFLOAT && !(r_sqr < max_radius_sqr)))
        {
            m.vel += into * (mag_dt / max(sqrt(r_sqr) + (r_sqr + epsilon), 1e-6));
        }
    }
    else if (kind == PA_ORBIT_POINT)
    {
        float3 dir = action_vec(a, 0u) - m.pos;
        float r_sqr = length2(dir);
        if (!(max_radius_sqr < P_MAXFLOAT && !(r_sqr < max_radius_sqr)))
        {
            m.vel += dir * (mag_dt / max(sqrt(r_sqr) + (r_sqr + epsilon), 1e-6));
        }
    }
    else if (kind == PA_SCATTER)
    {
        float3 dir = m.pos - action_vec(a, 0u);
        float r_sqr = length2(dir);
        if (r_sqr > 1e-10 && !(max_radius_sqr < P_MAXFLOAT && !(r_sqr < max_radius_sqr)))
        {
            float3 accel = div_r(dir, sqrt(r_sqr));
            m.vel += accel * (mag_dt / max(r_sqr + epsilon, 1e-6));
        }
    }
    else if (kind == PA_RANDOM_ACCEL)
    {
        FRandom r = make_random(g_seed, g_step, a, idx);
        m.vel += generate_domain(load_domain(a, 0u), r) * dt;
    }
    else if (kind == PA_RANDOM_DISPLACE)
    {
        FRandom r = make_random(g_seed, g_step, a, idx);
        m.pos += generate_domain(load_domain(a, 0u), r) * dt;
    }
    else if (kind == PA_RANDOM_VELOCITY)
    {
        FRandom r = make_random(g_seed, g_step, a, idx);
        m.vel = generate_domain(load_domain(a, 0u), r);
    }
    else if (kind == PA_RESTORE)
    {
        float time_left = g_state[a];
        if (time_left <= 1e-4)
        {
            m.pos = m.pos_b;
            m.vel = float3(0.0, 0.0, 0.0);
        }
        else
        {
            float t = time_left;
            float dt_sqr = dt * dt;
            float t_sqr_inv_2dt = dt * 2.0 / (t * t);
            float t_cub_inv_3dt_sqr = dt_sqr * 3.0 / (t * t * t);
            float b = (-2.0 * t * m.vel.x + 3.0 * m.pos_b.x - 3.0 * m.pos.x) * t_sqr_inv_2dt;
            float c = (t * m.vel.x - m.pos_b.x - m.pos_b.x + m.pos.x + m.pos.x) * t_cub_inv_3dt_sqr;
            m.vel.x += c + b;
            b = (-2.0 * t * m.vel.y + 3.0 * m.pos_b.y - 3.0 * m.pos.y) * t_sqr_inv_2dt;
            c = (t * m.vel.y - m.pos_b.y - m.pos_b.y + m.pos.y + m.pos.y) * t_cub_inv_3dt_sqr;
            m.vel.y += c + b;
            b = (-2.0 * t * m.vel.z + 3.0 * m.pos_b.z - 3.0 * m.pos.z) * t_sqr_inv_2dt;
            c = (t * m.vel.z - m.pos_b.z - m.pos_b.z + m.pos.z + m.pos.z) * t_cub_inv_3dt_sqr;
            m.vel.z += c + b;
        }
    }
    else if (kind == PA_SINK || kind == PA_SINK_VELOCITY)
    {
        FRandom r = make_random(g_seed, g_step, a, idx);
        float3 sample = (kind == PA_SINK) ? m.pos : m.vel;
        kill = !(within_domain(load_domain(a, 0u), sample, r) != (action_u(a) != 0u));
    }
    else if (kind == PA_SPEED_LIMIT)
    {
        float min_sqr = action_f(a, 0u) * action_f(a, 0u);
        float max_sqr = action_f(a, 1u) * action_f(a, 1u);
        float s_sqr = length2(m.vel);
        if (s_sqr < min_sqr && s_sqr > 1e-10)
        {
            m.vel *= action_f(a, 0u) / sqrt(s_sqr);
        }
        else if (s_sqr > max_sqr && s_sqr > 1e-10)
        {
            m.vel *= action_f(a, 1u) / sqrt(s_sqr);
        }
    }
    else if (kind == PA_TARGET_COLOR)
    {
        float scale_fac = action_f(a, 1u) * dt;
        if (!(m.age < action_f(a, 2u) * g_tm_max || m.age > action_f(a, 3u) * g_tm_max))
        {
            float f = 1.0 / 255.0;
            float al = f * float(m.color >> 24u);
            float rr = f * float((m.color >> 16u) & 0xFFu);
            float gg = f * float((m.color >> 8u) & 0xFFu);
            float bb = f * float(m.color & 0xFFu);
            float3 col = action_vec(a, 0u);
            m.color = particle_color(
                al + (action_f(a, 0u) - al) * scale_fac,
                rr + (col.x - rr) * scale_fac,
                gg + (col.y - gg) * scale_fac,
                bb + (col.z - bb) * scale_fac
            );
        }
    }
    else if (kind == PA_TARGET_SIZE)
    {
        float3 goal = action_vec(a, 0u);
        float3 scale = action_vec(a, 1u);
        m.size += (goal - m.size) * scale * dt;
    }
    else if (kind == PA_TARGET_ROTATE || kind == PA_TARGET_ROTATE_D)
    {
        float scale_fac = action_f(a, 0u) * dt;
        float r_goal = abs(action_vec(a, 0u).x);
        float sign_fac = (m.rot >= 0.0) ? scale_fac : -scale_fac;
        m.rot += (r_goal - abs(m.rot)) * sign_fac;
    }
    else if (kind == PA_TARGET_VELOCITY || kind == PA_TARGET_VELOCITY_D)
    {
        m.vel += (action_vec(a, 0u) - m.vel) * (action_f(a, 0u) * dt);
    }
    else if (kind == PA_VORTEX)
    {
        float3 center = action_vec(a, 0u);
        float3 axis = action_vec(a, 1u);
        float3 offset = m.pos - center;
        float r_sqr = length2(offset);
        if (r_sqr > 1e-10 && !(max_radius_sqr < P_MAXFLOAT && r_sqr > max_radius_sqr))
        {
            float rad = sqrt(r_sqr);
            float3 off_norm = div_r(offset, rad);
            float axis_proj = dot3(off_norm, axis);
            float3 w = axis * axis_proj;
            float3 u = off_norm - w;
            float3 v = cross3(axis, u);
            float theta = mag_dt / max(r_sqr + epsilon, 1e-6);
            offset = (u * cos(theta) + v * sin(theta) + w) * rad;
            m.pos = offset + center;
        }
    }
    else if (kind == PA_TURBULENCE)
    {
        float frequency = action_f(a, 0u);
        float magnitude = action_f(a, 1u);
        float eps = action_f(a, 2u);
        int octaves = int(action_u(a));
        float3 pv = m.pos + action_vec(a, 0u) * g_state[a];
        float d = fractal_sum3(pv, frequency, octaves);
        float3 dv = float3(
            fractal_sum3(float3(pv.x + eps, pv.y, pv.z), frequency, octaves),
            fractal_sum3(float3(pv.x, pv.y + eps, pv.z), frequency, octaves),
            fractal_sum3(float3(pv.x, pv.y, pv.z + eps), frequency, octaves)
        );
        dv = (dv - float3(d, d, d)) * magnitude;
        float vmo = sqrt((m.vel.x * m.vel.x + m.vel.z * m.vel.z) + m.vel.y * m.vel.y);
        m.vel += dv;
        float vmn = sqrt((m.vel.x * m.vel.x + m.vel.z * m.vel.z) + m.vel.y * m.vel.y);
        if (vmn > FLT_MIN_NORMAL)
        {
            m.vel *= vmo / vmn;
        }
    }
    StepResult res;
    res.p = m;
    res.kill = kill;
    return res;
}

uint source_rate(uint a, float dt)
{
    if (g_silent[a] != 0u)
    {
        return 0u;
    }
    float particle_rate = action_f(a, 1u);
    int rate = int(floor(particle_rate * dt));
    FRandom dither = make_random(g_seed, g_step, a, NO_INDEX);
    if (rand_f(dither) < particle_rate * dt - float(rate))
    {
        rate += 1;
    }
    uint max_p = def_u(g_def, D_MAX);
    if (g_count + uint(max(rate, 0)) > max_p)
    {
        rate = int(max_p) - int(g_count);
    }
    return uint(max(rate, 0));
}

void source_particle(uint a, uint k)
{
    uint df = def_flags();
    FRandom r = make_random(g_seed, g_step, a, k);
    FParticle p;
    p.pos = generate_domain(load_domain(a, 0u), r);
    float3 siz = generate_domain(load_domain(a, 3u), r);
    if ((action_flags(a) & AF_SINGLE_SIZE) != 0u)
    {
        siz = float3(siz.x, siz.x, siz.x);
    }
    float3 rt = generate_domain(load_domain(a, 2u), r);
    float3 vel = generate_domain(load_domain(a, 1u), r) + action_vec(a, 0u);
    float3 col = generate_domain(load_domain(a, 4u), r);
    float ag = action_f(a, 2u) + n_rand(action_f(a, 3u), r);
    p.pos_b = ((action_flags(a) & AF_VERTEXB_TRACKS) != 0u) ? p.pos : float3(0.0, 0.0, 0.0);
    p.size = siz;
    p.rot = rt.x;
    p.vel = vel;
    p.color = particle_color(action_f(a, 0u), col.x, col.y, col.z);
    p.age = ag;
    p.frame = 0u;
    p.flags = 0u;
    p.child = NO_INDEX;
    if ((df & DF_RANDOM_FRAME) != 0u)
    {
        int fcount = max(int(def_u(g_def, D_FRAMECOUNT)), 1);
        p.frame = uint(int(floor(float(rand_i(r) % fcount) * 255.0))) & 0xFFFFu;
    }
    if ((df & DF_ANIMATED) != 0u && (df & DF_RANDOM_PLAYBACK) != 0u && (rand_i(r) % 2) != 0)
    {
        p.flags |= 1u;
    }
    store_particle(g_slot + g_count + k, p);
}

void pairs_action(uint a, uint kind, float dt)
{
    float mag_dt = action_f(a, 0u) * dt;
    float epsilon = action_f(a, 1u);
    float max_radius_sqr = action_f(a, 2u) * action_f(a, 2u);
    for (uint i = 0u; i < g_count; ++i)
    {
        FParticle m = load_particle(g_slot + i);
        for (uint j = i + 1u; j < g_count; ++j)
        {
            FParticle mj = load_particle(g_slot + j);
            float3 to_him = mj.pos - m.pos;
            float l = length2(to_him);
            if (kind == PA_GRAVITATE)
            {
                l += P_EPS_S;
            }
            if (max_radius_sqr < P_MAXFLOAT && !(l < max_radius_sqr))
            {
                continue;
            }
            float3 acc = (kind == PA_GRAVITATE)
                ? (to_him * (mag_dt / (sqrt(l) * (l + epsilon))))
                : (mj.vel * (mag_dt / (l + epsilon)));
            m.vel += acc;
            mj.vel -= acc;
            store_particle(g_slot + j, mj);
        }
        store_particle(g_slot + i, m);
    }
}

void execute_action(uint a, float dt, uint t)
{
    uint kind = action_kind(a);
    bool kills = (kind == PA_KILL_OLD || kind == PA_SINK || kind == PA_SINK_VELOCITY);
    if (t == 0u)
    {
        if (kind == PA_KILL_OLD)
        {
            g_tm_max = action_f(a, 0u);
        }
        if (kind == PA_TURBULENCE)
        {
            g_state[a] += dt;
        }
        g_rate = (kind == PA_SOURCE) ? source_rate(a, dt) : 0u;
    }
    if (kills)
    {
        for (uint w = t; w < KILL_WORDS; w += THREADS)
        {
            g_kill[w] = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint count = g_count;
    if (kind == PA_SOURCE)
    {
        for (uint k = t; k < g_rate; k += THREADS)
        {
            source_particle(a, k);
        }
    }
    else if (kind == PA_GRAVITATE || kind == PA_MATCH_VELOCITY)
    {
        if (t == 0u)
        {
            pairs_action(a, kind, dt);
        }
    }
    else
    {
        for (uint i = t; i < count; i += THREADS)
        {
            FParticle m = load_particle(g_slot + i);
            StepResult res = execute_particle(a, kind, dt, i, m);
            if (res.kill)
            {
                mark_kill(i);
            }
            else if (!kills)
            {
                store_particle(g_slot + i, res.p);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0u)
    {
        if (kills)
        {
            for (int i = int(count) - 1; i >= 0; --i)
            {
                uint ui = uint(i);
                if (((g_kill[ui >> 5u] >> (ui & 31u)) & 1u) != 0u)
                {
                    remove_particle(ui);
                }
            }
        }
        if (kind == PA_SOURCE)
        {
            uint rate = g_rate;
            for (uint k = 0u; k < rate; ++k)
            {
                on_birth(count + k);
            }
            g_count = count + rate;
        }
        if (kind == PA_EXPLOSION)
        {
            g_state[a] += dt;
        }
        if (kind == PA_RESTORE)
        {
            g_state[a] -= dt;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

void animate_particles(uint t, float dt)
{
    bool animated = (def_flags() & (DF_FRAMED | DF_ANIMATED)) != 0u;
    if (animated)
    {
        float speed_fac = def_f(g_def, D_FRAMESPEED) * dt;
        float frame_count = float(int(def_u(g_def, D_FRAMECOUNT)));
        for (uint i = t; i < g_count; i += THREADS)
        {
            FParticle m = load_particle(g_slot + i);
            float dir_sign = ((m.flags & 1u) != 0u) ? -1.0 : 1.0;
            float f = float(m.frame) / 255.0 + dir_sign * speed_fac;
            if (f > frame_count) f -= frame_count;
            if (f < 0.0) f += frame_count;
            m.frame = uint(int(floor(f * 255.0))) & 0xFFFFu;
            store_particle(g_slot + i, m);
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

void write_sprite(uint slot, FParticle m)
{
    uint df = def_flags();
    float2 lt = float2(0.0, 0.0);
    float2 rb = float2(1.0, 1.0);
    if ((df & DF_FRAMED) != 0u)
    {
        int frame = int(floor(float(m.frame) / 255.0));
        int dim_x = max(int(def_u(g_def, D_FRAMEDIMX)), 1);
        float2 fsize = float2(def_f(g_def, D_FRAMESIZE), def_f(g_def, D_FRAMESIZE + 1u));
        lt = float2(float(frame % dim_x) * fsize.x, float(frame / dim_x) * fsize.y);
        rb = lt + fsize;
    }
    float rx = m.size.x * 0.5;
    float ry = m.size.y * 0.5;
    float speed = 0.0;
    if ((df & DF_VELOCITY_SCALE) != 0u)
    {
        speed = len_v(m.vel);
        rx += speed * def_f(g_def, D_VELSCALE);
        ry += speed * def_f(g_def, D_VELSCALE + 1u);
    }
    float mode = 0.0;
    float3 t_axis = float3(0.0, 0.0, 0.0);
    float3 r_axis = float3(0.0, 0.0, 0.0);
    if ((df & DF_ALIGN_TO_PATH) != 0u)
    {
        speed = len_v(m.vel);
        float3 ap = float3(def_f(g_def, D_APROT), def_f(g_def, D_APROT + 1u), def_f(g_def, D_APROT + 2u));
        if (speed < P_EPS_S && (df & DF_WORLD_ALIGN) != 0u)
        {
            float h = ap.y;
            float p = ap.x;
            float b = ap.z;
            float sh = sin(h);
            float ch = cos(h);
            float sp = sin(p);
            float cp = cos(p);
            float sb = sin(b);
            float cb = cos(b);
            mode = 2.0;
            r_axis = float3(ch * cb - sp * sh * sb, -cp * sb, sp * ch * sb + sh * cb);
            t_axis = float3(-cp * sh, sp, cp * ch);
        }
        else if (speed >= P_EPS_S && (df & DF_FACE_ALIGN) != 0u)
        {
            float3 k = div_v(m.vel, speed);
            float3 j = float3(0.0, 1.0, 0.0);
            if (abs(dot3(j, k)) > 0.99)
            {
                j = float3(0.0, 0.0, 1.0);
            }
            float3 i = cross3(j, k);
            i *= sqrt(1.0 / max(length2(i), FLT_MIN_NORMAL));
            j = cross3(k, i);
            j *= sqrt(1.0 / max(length2(j), FLT_MIN_NORMAL));
            mode = 2.0;
            t_axis = j;
            r_axis = i;
        }
        else
        {
            mode = 1.0;
            if (speed >= P_EPS_S)
            {
                t_axis = div_v(m.vel, speed);
            }
            else
            {
                float h = -ap.y;
                float p = -ap.x;
                t_axis = float3(-cos(p) * sin(h), sin(p), cos(p) * cos(h));
            }
        }
    }
    float f = 1.0 / 255.0;
    uint base = slot * RENDER_TEXELS;
    // Store in X-Ray space; `csParticleExpandQuads` billboards with X-Ray camera axes and converts `Z -> -Z`!
    gRenderData[base + 0u] = float4(m.pos.x, m.pos.y, m.pos.z, mode);
    gRenderData[base + 1u] = float4(
        f * float((m.color >> 16u) & 0xFFu),
        f * float((m.color >> 8u) & 0xFFu),
        f * float(m.color & 0xFFu),
        f * float(m.color >> 24u)
    );
    gRenderData[base + 2u] = float4(rx, ry, sin(m.rot), cos(m.rot));
    gRenderData[base + 3u] = float4(t_axis, 0.0);
    gRenderData[base + 4u] = float4(lt.x, lt.y, rb.x, rb.y);
    gRenderData[base + 5u] = float4(r_axis, 0.0);
}

void write_dead(uint slot)
{
    gRenderData[slot * RENDER_TEXELS + 0u] = float4(0.0, 0.0, 0.0, -1.0);
}

void effect_main(uint list_offset, uint list_count, uint3 group_id, uint t)
{
    uint index = group_id.y * 65535u + group_id.x;
    if (index >= list_count)
    {
        return;
    }
    GpuXrayParticleUniforms u = gPartUni[0];
    if (t == 0u)
    {
        uint e = gFrameInputs[list_offset + index];
        uint d = emitter_u(e, E_DEF);
        uint flags = emitter_u(e, E_FLAGS);
        uint frame_ms = emitter_u(e, E_FRAMEMS);
        g_emitter = e;
        g_def = d;
        g_flags = flags;
        g_count = emitter_u(e, E_COUNT);
        g_mem_dt = emitter_u(e, E_MEMDT);
        g_elapsed = emitter_f(e, E_ELAPSED);
        g_seed = emitter_u(e, E_SEED);
        g_step = emitter_u(e, E_STEP);
        g_slot = emitter_u(e, E_SLOT);
        g_action_state = emitter_u(e, E_ACTIONSTATE);
        g_item = emitter_u(e, E_ITEM);
        g_region = emitter_u(e, E_REGION);
        g_frame_ms = frame_ms;
        g_max = def_u(d, D_MAX);
        g_action_count = min(def_u(d, D_ACTIONCOUNT), MAX_ACTIONS);
        g_steps = 0u;
        g_break = 0u;
        if ((flags & EF_INUSE) == 0u)
        {
            bool need_clear = ((flags & EF_CLEARED) == 0u) || (u.forceRender != 0u);
            g_run_state = need_clear ? 1u : 0u;
        }
        else
        {
            bool changed = (u.forceRender != 0u) || (frame_ms > 0u) || ((flags & (EF_DIRTY | EF_CLEARED)) != 0u);
            g_run_state = changed ? 2u : 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint run_state = g_run_state;
    if (run_state == 0u)
    {
        return;
    }
    if (run_state == 1u)
    {
        uint max_p = g_max;
        uint slot = g_slot;
        for (uint i = t; i < max_p; i += THREADS)
        {
            write_dead(slot + i);
        }
        if (t == 0u)
        {
            set_emitter_u(g_emitter, E_FLAGS, g_flags | EF_CLEARED);
        }
        return;
    }

    uint e = g_emitter;
    FMatrix m;
    m.i = float3(emitter_f(e, E_M + 0u), emitter_f(e, E_M + 1u), emitter_f(e, E_M + 2u));
    m.j = float3(emitter_f(e, E_M + 4u), emitter_f(e, E_M + 5u), emitter_f(e, E_M + 6u));
    m.k = float3(emitter_f(e, E_M + 8u), emitter_f(e, E_M + 9u), emitter_f(e, E_M + 10u));
    m.c = float3(emitter_f(e, E_M + 12u), emitter_f(e, E_M + 13u), emitter_f(e, E_M + 14u));
    float3 vel = float3(emitter_f(e, E_VEL + 0u), emitter_f(e, E_VEL + 1u), emitter_f(e, E_VEL + 2u));
    FMatrix mt;
    mt.i = float3(1.0, 0.0, 0.0);
    mt.j = float3(0.0, 1.0, 0.0);
    mt.k = float3(0.0, 0.0, 1.0);
    mt.c = m.c;

    uint first = def_u(g_def, D_ACTIONFIRST);
    for (uint a = t; a < g_action_count; a += THREADS)
    {
        for (uint k = 0u; k < ACTION_VECS; ++k)
        {
            g_action[a * ACTION_VECS + k] = load_table_action_vec((first + a) * ACTION_VECS + k);
        }
        g_state[a] = asfloat(gActionStates[g_action_state + a * 2u]);
        g_silent[a] = gActionStates[g_action_state + a * 2u + 1u];
        uint kind = action_kind(a);
        FMatrix xf = ((action_flags(a) & AF_ALLOW_ROTATE) != 0u) ? m : mt;
        if (kind == PA_AVOID || kind == PA_BOUNCE || kind == PA_SINK)
        {
            store_domain(a, 0u, transform_domain(load_domain(a, 0u), xf));
        }
        else if (kind == PA_EXPLOSION || kind == PA_ORBIT_POINT || kind == PA_SCATTER)
        {
            set_action_vec(a, 0u, transform_tiny(xf, action_vec(a, 0u)));
        }
        else if (kind == PA_JET)
        {
            set_action_vec(a, 0u, transform_tiny(xf, action_vec(a, 0u)));
            store_domain(a, 0u, transform_domain_dir(load_domain(a, 0u), xf));
        }
        else if (kind == PA_ORBIT_LINE || kind == PA_VORTEX)
        {
            float3 c_pt = transform_tiny(xf, action_vec(a, 0u));
            float3 ax = transform_dir(xf, action_vec(a, 1u));
            set_action_vec(a, 0u, c_pt);
            set_action_vec(a, 1u, ax);
        }
        else if (kind == PA_RANDOM_ACCEL || kind == PA_RANDOM_DISPLACE
            || kind == PA_RANDOM_VELOCITY || kind == PA_SINK_VELOCITY)
        {
            store_domain(a, 0u, transform_domain_dir(load_domain(a, 0u), xf));
        }
        else if (kind == PA_SOURCE)
        {
            store_domain(a, 0u, transform_domain(load_domain(a, 0u), xf));
            store_domain(a, 1u, transform_domain_dir(load_domain(a, 1u), xf));
            set_action_vec(a, 0u, vel * action_f(a, 4u));
        }
        else if (kind == PA_TARGET_VELOCITY || kind == PA_TARGET_VELOCITY_D)
        {
            set_action_vec(a, 0u, transform_dir(xf, action_vec(a, 0u)));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint action_count = g_action_count;

    if (t == 0u && (g_flags & EF_PLAYING) != 0u && g_frame_ms > 0u)
    {
        g_mem_dt += g_frame_ms;
        uint steps = 0u;
        if (g_mem_dt >= UDT_STEP)
        {
            steps = min(g_mem_dt / UDT_STEP, 3u);
            g_mem_dt = g_mem_dt % UDT_STEP;
        }
        g_steps = steps;
    }
    GroupMemoryBarrierWithGroupSync();
    uint steps = g_steps;
    uint df = def_flags();

    for (uint step = 0u; step < steps; ++step)
    {
        GroupMemoryBarrierWithGroupSync();
        if (t == 0u)
        {
            if ((df & DF_TIME_LIMIT) != 0u && (g_flags & EF_DEFERRED) == 0u)
            {
                g_elapsed -= FDT_STEP;
                if (g_elapsed < 0.0)
                {
                    g_elapsed = def_f(g_def, D_TIMELIMIT);
                    for (uint a = 0u; a < action_count; ++a)
                    {
                        if (action_kind(a) == PA_SOURCE)
                        {
                            g_silent[a] = 1u;
                        }
                    }
                    g_flags |= EF_DEFERRED;
                    g_break = 1u;
                }
            }
            g_tm_max = 1.0;
        }
        GroupMemoryBarrierWithGroupSync();
        if (g_break != 0u)
        {
            break;
        }
        for (uint a = 0u; a < action_count; ++a)
        {
            execute_action(a, FDT_STEP, t);
        }
        animate_particles(t, FDT_STEP);
        collide_particles(t, FDT_STEP);
        if (t == 0u)
        {
            g_step += 1u;
            if ((g_flags & EF_DEFERRED) != 0u && g_count == 0u)
            {
                g_flags &= ~(EF_PLAYING | EF_DEFERRED);
                g_break = 1u;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (g_break != 0u)
        {
            break;
        }
    }

    if (g_item != NO_INDEX
        && (g_flags & EF_PLAYING) != 0u
        && (gItems[g_item * ITEM_DWORDS + I_FLAGS] & IF_ON_PLAY_CHILD) != 0u)
    {
        for (uint i = t; i < g_count; i += THREADS)
        {
            FParticle p = load_particle(g_slot + i);
            if (p.child != NO_INDEX)
            {
                float3 v = div_v(p.pos - p.pos_b, FDT_STEP);
                set_emitter_f(p.child, E_M + 12u, p.pos.x);
                set_emitter_f(p.child, E_M + 13u, p.pos.y);
                set_emitter_f(p.child, E_M + 14u, p.pos.z);
                set_emitter_f(p.child, E_VEL + 0u, v.x);
                set_emitter_f(p.child, E_VEL + 1u, v.y);
                set_emitter_f(p.child, E_VEL + 2u, v.z);
            }
        }
    }

    uint max_p = g_max;
    uint live_count = g_count;
    uint slot_base = g_slot;
    for (uint i = t; i < max_p; i += THREADS)
    {
        if (i < live_count)
        {
            write_sprite(slot_base + i, load_particle(slot_base + i));
        }
        else
        {
            write_dead(slot_base + i);
        }
    }

    if (t == 0u)
    {
        uint flags = g_flags & ~(EF_DIRTY | EF_CLEARED);
        if ((flags & (EF_PLAYING | EF_CHILD | EF_INUSE)) == (EF_CHILD | EF_INUSE))
        {
            if ((flags & EF_RELATED) != 0u)
            {
                if ((flags & EF_REWIND) != 0u)
                {
                    for (uint a = 0u; a < action_count; ++a)
                    {
                        uint kind = action_kind(a);
                        if (kind == PA_SOURCE) g_silent[a] = 0u;
                        if (kind == PA_EXPLOSION || kind == PA_TURBULENCE) g_state[a] = 0.0;
                    }
                    flags = (flags & ~EF_DEFERRED) | EF_PLAYING;
                }
            }
            else
            {
                flags &= ~EF_INUSE;
            }
        }
        for (uint a = 0u; a < action_count; ++a)
        {
            gActionStates[g_action_state + a * 2u] = asuint(g_state[a]);
            gActionStates[g_action_state + a * 2u + 1u] = g_silent[a];
        }
        set_emitter_u(e, E_FLAGS, flags);
        set_emitter_u(e, E_COUNT, live_count);
        set_emitter_u(e, E_MEMDT, g_mem_dt);
        set_emitter_f(e, E_ELAPSED, g_elapsed);
        set_emitter_u(e, E_STEP, g_step);
        set_emitter_u(e, E_FRAMEMS, 0u);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csParticleEffectMain(uint3 group_id : SV_GroupID, uint3 local_id : SV_GroupThreadID)
{
    GpuXrayParticleUniforms u = gPartUni[0];
    effect_main(u.effectsOffset, u.effectCount, group_id, local_id.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csParticleEffectChild(uint3 group_id : SV_GroupID, uint3 local_id : SV_GroupThreadID)
{
    GpuXrayParticleUniforms u = gPartUni[0];
    effect_main(u.childrenOffset, u.childCount, group_id, local_id.x);
}

// ============================================================================
// Zero-Readback Deformable BLAS Quad Expansion (`csParticleExpandQuads`)
// ============================================================================

struct GpuXrayParticleExpandUniforms
{
    float4 camRight;
    float4 camUp;
    float4 camFwd;
    uint spanCount;
    uint clearCount;
    uint totalSlots;
    uint pad0;
};

struct GpuXrayParticleSpanGpu
{
    uint firstPackedVert;
    uint firstDeformVert;
    uint quadOffset;
    uint slotFirst;
    uint slotCount;
    uint activeQuads;
    uint totalQuads;
    uint pad0;
};

struct GpuParticleOutPackedVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
    float3 prevPosition;
    uint packedColor;
};

[[vk::binding(0, 0)]] StructuredBuffer<GpuXrayParticleExpandUniforms> gExpUni;
[[vk::binding(1, 0)]] StructuredBuffer<GpuXrayParticleSpanGpu> gExpSpans;
[[vk::binding(2, 0)]] StructuredBuffer<GpuXrayParticleSpanGpu> gExpClears;
[[vk::binding(3, 0)]] StructuredBuffer<float4> gExpRenderData;
[[vk::binding(4, 0)]] RWStructuredBuffer<GpuParticleOutPackedVertex> gExpOutPackedVerts;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gExpOutBlasPositionsF32;

float3 xrayToMonorok(float3 p)
{
    return float3(p.x, p.y, -p.z);
}

uint packLinearRgbaVertexColorGpu(float3 linRgb, float linAlpha)
{
    uint r8 = uint(round(sqrt(clamp(linRgb.x, 0.0, 1.0)) * 255.0)) & 0xFFu;
    uint g8 = uint(round(sqrt(clamp(linRgb.y, 0.0, 1.0)) * 255.0)) & 0xFFu;
    uint b8 = uint(round(sqrt(clamp(linRgb.z, 0.0, 1.0)) * 255.0)) & 0xFFu;
    uint a8 = uint(round(clamp(linAlpha, 0.0, 1.0) * 255.0)) & 0xFFu;
    uint packed = r8 | (g8 << 8u) | (b8 << 16u) | (a8 << 24u);
    return (packed == 0u) ? 1u : packed;
}

void writeCollapsedQuad(uint firstPackedV, uint firstDeformV, float3 deadPos)
{
    [unroll]
    for (uint k = 0u; k < 4u; ++k)
    {
        GpuParticleOutPackedVertex pv;
        pv.position = deadPos;
        pv.u = 0.0;
        pv.normal = float3(0.0, 1.0, 0.0);
        pv.v = 0.0;
        pv.prevPosition = deadPos;
        pv.packedColor = 1u;
        gExpOutPackedVerts[firstPackedV + k] = pv;
        uint bf = (firstDeformV + k) * 3u;
        gExpOutBlasPositionsF32[bf + 0u] = deadPos.x;
        gExpOutBlasPositionsF32[bf + 1u] = deadPos.y;
        gExpOutBlasPositionsF32[bf + 2u] = deadPos.z;
    }
}

float3 resolveSpanCollapsedAnchor(GpuXrayParticleExpandUniforms uni, GpuXrayParticleSpanGpu span)
{
    uint probeCount = min(span.slotCount, 32u);
    for (uint i = 0u; i < probeCount; ++i)
    {
        uint s = span.slotFirst + i;
        if (s < uni.totalSlots)
        {
            float4 p0 = gExpRenderData[s * RENDER_TEXELS];
            if (p0.w >= -0.5)
            {
                return xrayToMonorok(p0.xyz);
            }
        }
    }
    return float3(uni.camRight.w, uni.camUp.w, uni.camFwd.w);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csParticleExpandQuads(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    GpuXrayParticleExpandUniforms uni = gExpUni[0];
    if (gid.y >= uni.spanCount)
    {
        return;
    }
    GpuXrayParticleSpanGpu span = gExpSpans[gid.y];
    uint localQuad = tid.x;
    if (localQuad >= span.slotCount)
    {
        return;
    }
    uint dstQuad = span.quadOffset + localQuad;
    if (dstQuad >= span.totalQuads)
    {
        return;
    }
    uint firstPackedV = span.firstPackedVert + dstQuad * 4u;
    uint firstDeformV = span.firstDeformVert + dstQuad * 4u;
    uint slot = span.slotFirst + localQuad;
    if (slot >= uni.totalSlots)
    {
        writeCollapsedQuad(firstPackedV, firstDeformV, resolveSpanCollapsedAnchor(uni, span));
        return;
    }

    uint base = slot * RENDER_TEXELS;
    float4 d0 = gExpRenderData[base + 0u];
    if (d0.w < -0.5)
    {
        writeCollapsedQuad(firstPackedV, firstDeformV, resolveSpanCollapsedAnchor(uni, span));
        return;
    }
    float4 d1 = gExpRenderData[base + 1u];
    float4 d2 = gExpRenderData[base + 2u];
    float4 d3 = gExpRenderData[base + 3u];
    float4 d4 = gExpRenderData[base + 4u];
    float4 d5 = gExpRenderData[base + 5u];

    float3 camRight = uni.camRight.xyz;
    float3 camUp = uni.camUp.xyz;
    float3 camFwd = uni.camFwd.xyz;

    float3 tAxis = camUp;
    float3 rAxis = camRight;
    if (d0.w > 0.5 && d0.w < 1.5)
    {
        tAxis = d3.xyz;
        float3 cr = cross3(tAxis, camFwd);
        float lenSq = length2(cr);
        rAxis = (lenSq > 1e-16) ? (cr * rsqrt(lenSq)) : camRight;
    }
    else if (d0.w >= 1.5)
    {
        tAxis = d3.xyz;
        rAxis = d5.xyz;
    }

    float rx = d2.x;
    float ry = d2.y;
    float sina = d2.z;
    float cosa = d2.w;
    float3 vr = (tAxis * sina + rAxis * cosa) * rx;
    float3 vt = (tAxis * cosa - rAxis * sina) * ry;
    float3 a = vt - vr;
    float3 b = vt + vr;
    float3 spPos = d0.xyz;

    float3 corners[4] = {
        xrayToMonorok(spPos - b),
        xrayToMonorok(spPos + a),
        xrayToMonorok(spPos - a),
        xrayToMonorok(spPos + b)
    };
    float2 uvs[4] = {
        float2(d4.x, d4.w),
        float2(d4.x, d4.y),
        float2(d4.z, d4.w),
        float2(d4.z, d4.y)
    };
    float3 linRgb = pow(clamp(d1.xyz, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)), float3(2.2, 2.2, 2.2));
    uint packedCol = packLinearRgbaVertexColorGpu(linRgb, d1.w);
    float3 outNrm = normalize_safe(-xrayToMonorok(camFwd));

    [unroll]
    for (uint k = 0u; k < 4u; ++k)
    {
        GpuParticleOutPackedVertex pv;
        pv.position = corners[k];
        pv.u = uvs[k].x;
        pv.normal = outNrm;
        pv.v = uvs[k].y;
        pv.prevPosition = corners[k];
        pv.packedColor = packedCol;
        gExpOutPackedVerts[firstPackedV + k] = pv;
        uint bf = (firstDeformV + k) * 3u;
        gExpOutBlasPositionsF32[bf + 0u] = corners[k].x;
        gExpOutBlasPositionsF32[bf + 1u] = corners[k].y;
        gExpOutBlasPositionsF32[bf + 2u] = corners[k].z;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csParticleClearTailQuads(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    GpuXrayParticleExpandUniforms uni = gExpUni[0];
    if (gid.y >= uni.clearCount)
    {
        return;
    }
    GpuXrayParticleSpanGpu clr = gExpClears[gid.y];
    uint tailCount = (clr.totalQuads > clr.activeQuads) ? (clr.totalQuads - clr.activeQuads) : 0u;
    if (tid.x >= tailCount)
    {
        return;
    }
    float3 deadPos = (clr.activeQuads > 0u)
        ? float3(
            gExpOutBlasPositionsF32[clr.firstDeformVert * 3u + 0u],
            gExpOutBlasPositionsF32[clr.firstDeformVert * 3u + 1u],
            gExpOutBlasPositionsF32[clr.firstDeformVert * 3u + 2u]
        )
        : float3(uni.camRight.w, uni.camUp.w, uni.camFwd.w);
    uint dstQuad = clr.activeQuads + tid.x;
    writeCollapsedQuad(clr.firstPackedVert + dstQuad * 4u, clr.firstDeformVert + dstQuad * 4u, deadPos);
}
