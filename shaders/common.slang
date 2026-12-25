// Monorok Engine — Shared CPU/GPU Slang Shader Module (SPEC.md SHD-001, SHD-004, REN-004, REN-005)
module common;

#include "modules/tonemap_agx.slang"

public struct CameraUniforms
{
    public float4x4 clipFromWorld;
    public float4x4 prevClipFromWorld;
    public float3 cameraWorldPos;
    public float exposureEv100;
};

public struct GpuInstanceData
{
    public float4x4 worldFromLocal;
    public float4x4 prevWorldFromLocal;
    public uint meshletAssetId;
    public uint materialSlot;
    public uint castShadows;
    public uint pad0;
};

public struct GpuMeshletBound
{
    public float3 center;
    public float radius;
    public float3 coneAxis;
    public float coneCutoffCos;
};

// AgX-inspired neutral filmic polynomial curve mapping scene-referred linear HDR to [0, 1] SDR (REN-004).
public float3 applyAgxFilmic(float3 linearHdr, float exposureScale)
{
    return agxFilmicCanonical(linearHdr * exposureScale);
}
