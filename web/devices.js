// Keep the selected preference distinct from the device actually running a job.
export function deviceOptions(select, available, value) {
  const choices = ['auto', 'cuda', 'mps', 'cpu'].map(key => {
    const enabled = key === 'auto' || available.includes(key);
    const label = key === 'auto' ? '自动' : key.toUpperCase() + (enabled ? '' : '（不可用）');
    const option = new Option(label, key);
    option.disabled = !enabled;
    return option;
  });
  select.replaceChildren(...choices);
  select.value = value ?? 'auto';
}

export function performanceText(stats) {
  const items = [];
  if (stats.device) items.push('更新 ' + stats.device.toUpperCase());
  if (stats.updatesPerSecond != null) items.push(stats.updatesPerSecond.toLocaleString('zh-CN') + ' 次更新/秒');
  if (stats.inferenceDevice) items.push('推理 ' + stats.inferenceDevice.toUpperCase());
  if (stats.inferencesPerSecond != null) items.push(stats.inferencesPerSecond.toLocaleString('zh-CN') + ' 次推理/秒');
  if (stats.inferenceBatch > 1) items.push('平均每批 ' + stats.inferenceBatch + ' 个局面');
  return items.join(' · ');
}
