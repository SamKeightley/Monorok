// Monorok Engine — Shared CPU/GPU Slang Shader Module (SPEC.md SHD-001, SHD-004, REN-004, REN-005)
module common;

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
    float3 exposed = max(linearHdr * exposureScale, float3(0.0, 0.0, 0.0));
    float3 logEncoded = clamp((log2(exposed + 1e-5) + 10.0) / 16.5, 0.0, 1.0);
    float3 x2 = logEncoded * logEncoded;
    float3 x4 = x2 * x2;
    return clamp(15.5 * x4 * x2 - 40.14 * x4 * logEncoded + 31.96 * x4 - 6.868 * x2 * logEncoded + 0.4298 * x2 + 0.1191 * logEncoded - 0.00232, 0.0, 1.0);
}
