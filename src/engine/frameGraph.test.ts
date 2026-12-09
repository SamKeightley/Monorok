import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeFrameGraph,
  GRAPHICS_BACKENDS,
  QUALITY_PRESETS,
  uncappedBudgetUtilizationPct,
} from './frameGraph';

test('computeFrameGraph schedules all passes across DX12, Vulkan, and Metal', () => {
  for (const backend of ['dx12', 'vulkan', 'metal'] as const) {
    for (const preset of ['1440p_ref', '4k_aaaa', '120hz_perf'] as const) {
      const summary = computeFrameGraph(backend, preset);
      assert.equal(summary.backend.id, GRAPHICS_BACKENDS[backend].id);
      assert.equal(summary.preset.id, QUALITY_PRESETS[preset].id);
      assert.equal(summary.passes.length, 6);
      assert.ok(summary.totalGpuMs > 0);
      assert.ok(summary.serialSumMs >= summary.totalGpuMs);
      assert.ok(summary.asyncOverlapSavedMs > 0, 'Async compute should save GPU frame time');
      assert.ok(summary.estimatedFps >= 30);
    }
  }
});

test('4K AAAA Path takes longer per frame than 120Hz Competitive preset', () => {
  const fourK = computeFrameGraph('vulkan', '4k_aaaa');
  const perf = computeFrameGraph('vulkan', '120hz_perf');
  assert.ok(fourK.totalGpuMs > perf.totalGpuMs);
  assert.equal(perf.withinBudget, true);
  assert.equal(fourK.withinBudget, true);
  assert.equal(
    fourK.budgetUtilizationPct,
    uncappedBudgetUtilizationPct(fourK.totalGpuMs, fourK.preset.frameBudgetMs),
  );
});

test('budget utilization is not clamped at 100 percent', () => {
  assert.ok(uncappedBudgetUtilizationPct(20, 8.33) > 100);
});
