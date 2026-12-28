const get = id => document.getElementById('samples-' + id);
const panel = get('panel');
const enabled = get('enabled');
const status = get('status');
const files = get('files');
let busy = false;

async function request(path = '', body) {
  const options = body == null ? {} : { method: 'POST', body };
  const response = await fetch('/api/samples' + path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '无法读取样本库');
  return data;
}

async function refresh(task) {
  if (busy) return;
  busy = true;
  const controls = panel.querySelectorAll('button, input');
  for (const control of controls) control.disabled = true;
  try {
    const data = await (task ? task() : request());
    enabled.checked = data.enabled;
    for (const key of ['usable', 'policy', 'exact', 'pending']) {
      get(key).textContent = data[key].toLocaleString('zh-CN');
    }
    get('total').textContent = '去重后共 ' + data.positions.toLocaleString('zh-CN') +
      ' 个公开局面 · ' + (data.enabled ? '搜索结束时自动保存，长搜索定期保存' : '已暂停自动采集');
    get('error').hidden = !data.error;
    get('error').textContent = data.error ? '最近一次采集失败。' + data.error : '';
  } catch (error) {
    status.textContent = error.message;
    if (task) setTimeout(() => refresh(), 0);
  } finally {
    busy = false;
    for (const control of controls) control.disabled = false;
  }
}

enabled.addEventListener('change', () => refresh(async () => {
  const data = await request('', JSON.stringify({ enabled: enabled.checked }));
  status.textContent = data.enabled ? '已启用本地采集。' : '已暂停采集，原有样本仍保留。';
  return data;
}));
get('refresh').addEventListener('click', () => refresh());
get('archives').addEventListener('click', () => refresh(async () => {
  status.textContent = '正在读取本机搜索存档…';
  const result = await request('/archives', '{}');
  status.textContent = '存档导入完成，新增或更新 ' + result.changed + ' 条记录。';
  return request();
}));
get('merge').addEventListener('click', () => files.click());
files.addEventListener('change', () => {
  const selected = [...files.files];
  files.value = '';
  if (!selected.length) return;
  refresh(async () => {
    let changed = 0;
    for (const [i, file] of selected.entries()) {
      status.textContent = '正在合并 ' + (i + 1) + ' / ' + selected.length + '…';
      try {
        changed += (await request('/merge', file)).changed;
      } catch (error) {
        throw new Error('已完成 ' + i + ' 个包。' + file.name + ' 合并失败。' + error.message);
      }
    }
    status.textContent = '已合并 ' + selected.length + ' 个包，新增或更新 ' + changed + ' 条记录。';
    return request();
  });
});
new MutationObserver(() => { if (!panel.hidden) refresh(); }).observe(panel, { attributeFilter: ['hidden'] });
setInterval(() => { if (!panel.hidden && !document.hidden) refresh(); }, 5000);
