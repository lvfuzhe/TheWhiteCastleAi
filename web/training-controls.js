import { deviceOptions, performanceText } from './devices.js';

const byId = id => document.getElementById(id);
const count = n => n == null ? '—' : n.toLocaleString('zh-CN');
const states = {
  idle: '待开始', starting: '启动中', running: '训练中', pausing: '正在暂停',
  paused: '已暂停', finishing: '本轮后停止', stopping: '正在终止',
  stopped: '已停止', completed: '已完成', failed: '训练出错'
};
const stages = {
  play: ['自博弈', '局'], update: ['网络更新', '次'], baseline: ['对基线评测', '组'],
  champion: ['晋级评测', '组'], save: ['保存检查点', '次'], saved: ['已保存', '次']
};
const presets = {
  small: { epochs: 1, games: 8, simulations: 8, workers: 2, evalGames: 4, samplePercent: 20,
    lr: null, capacity: 8192, batchSize: 128, updates: 0 },
  large: { epochs: 1, games: 200, simulations: 32, workers: 4, evalGames: 64, samplePercent: 20,
    lr: 0.0001, capacity: 65536, batchSize: 256, updates: 128 }
};

async function request(path, body) {
  const response = await fetch('/api/' + path, body == null ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? '无法获取训练状态。');
  return data;
}

export function initTraining(refreshHistory) {
  const panel = byId('training-panel');
  const form = byId('training-form');
  const fields = byId('job-settings');
  const inputs = [...fields.querySelectorAll('input')];
  const trainingDevice = byId('job-device');
  const inferenceDevice = byId('job-inference');
  const start = byId('job-start'), pause = byId('job-pause');
  const finish = byId('job-finish'), stop = byId('job-stop');
  const progress = byId('job-progress');
  const error = byId('job-error');
  let job, usable, changing = false, reading = false, timer;
  let version = 0;

  function showError(message) {
    error.textContent = message ?? '';
    error.hidden = !message;
  }

  function settings() {
    const values = Object.fromEntries(inputs.map(input => [input.name, input.value === '' ? null : input.valueAsNumber]));
    return { ...values, device: trainingDevice.value, inferenceDevice: inferenceDevice.value };
  }

  function budget() {
    const { games, epochs, evalGames } = settings();
    const text = games && epochs && evalGames
      ? '计划自博弈 ' + count(games * epochs) + ' 局 · 换座评测 ' + count(4 * evalGames * epochs) + ' 局'
      : '请填写完整的训练参数';
    byId('job-budget').textContent = text + (usable == null ? '' : ' · 可用手动样本 ' + count(usable) + ' 个');
    const lr = form.elements.lr;
    lr.setCustomValidity(lr.value !== '' && lr.valueAsNumber <= 0 ? '学习率必须为正数，也可以留空。' : '');
  }

  function fill(values) {
    for (const input of inputs) input.value = values[input.name] ?? '';
    budget();
  }

  function controls() {
    const active = job?.active;
    const paused = job?.state === 'paused';
    const stopping = job?.state === 'stopping';
    const ending = job?.state === 'finishing';
    fields.disabled = !job || active || changing;
    start.hidden = Boolean(active);
    start.disabled = fields.disabled || Boolean(job?.unavailable);
    start.textContent = job?.checkpoint ? '继续训练' : '开始训练';
    pause.hidden = finish.hidden = stop.hidden = !active;
    pause.disabled = finish.disabled = changing || stopping || ending || job?.state === 'pausing';
    stop.disabled = changing || stopping;
    pause.textContent = paused ? '继续训练' : '暂停训练';
    pause.dataset.resume = String(paused);
  }

  function render(next) {
    // Polls must not overwrite a new configuration being edited after a run.
    if (!job || job.id !== next.id || (next.active && !job.active)) {
      deviceOptions(trainingDevice, next.devices, next.settings.device);
      deviceOptions(inferenceDevice, next.devices, next.settings.inferenceDevice);
      fill(next.settings);
    }
    if (next.state === 'stopped' && next.progress && job?.state !== 'stopped') {
      const completed = next.progress.round - (next.progress.stage === 'saved' ? 0 : 1);
      form.elements.epochs.value = Math.max(1, next.settings.epochs - completed);
      budget();
    }
    const saved = job?.active && (!next.active || (next.progress?.round ?? 0) > (job.progress?.round ?? 1));
    job = next;
    const p = job.progress;
    const hardware = job.devices.map(name => name.toUpperCase()).join(' / ') || '未检测到 PyTorch';
    byId('job-performance').textContent = p ? performanceText(p)
      : '可用设备 ' + hardware + ' · 自动训练优先使用 ' + (job.devices[0]?.toUpperCase() ?? '—');
    const warning = byId('job-device-warning');
    warning.textContent = [p?.deviceWarning, p?.inferenceWarning].filter(Boolean).join(' ');
    warning.hidden = !warning.textContent;
    byId('training-tab').dataset.active = String(job.active);
    byId('job-state').textContent = states[job.state];
    byId('job-state').dataset.state = job.state;
    byId('job-source').textContent = '目录 · ' + job.directory;
    if (p) {
      const [name, unit] = stages[p.stage];
      byId('job-phase').textContent = '第 ' + p.epoch + ' 代 · ' + name;
      byId('job-count').textContent = '第 ' + p.round + ' / ' + job.settings.epochs + ' 轮 · ' +
        (p.stage === 'saved' ? '累计 ' + count(p.totalGames) + ' 局' : count(p.done) + ' / ' + count(p.target) + ' ' + unit) +
        (p.searchSamples == null ? '' : ' · 混入 ' + count(p.searchSamples) + ' 个样本');
      progress.max = p.target;
      progress.value = p.done;
    } else {
      byId('job-phase').textContent = job.checkpoint
        ? job.savedEpoch == null ? '从本地检查点继续' : '从第 ' + job.savedEpoch + ' 代继续 · 累计 ' + count(job.totalGames) + ' 局'
        : '使用第 ' + count(job.initialEpoch) + ' 代权重初始化';
      byId('job-count').textContent = job.active ? '正在准备训练环境…' : job.checkpoint ? '保留优化器和回放池' : '本地代数从 0 开始';
      if (job.active) progress.removeAttribute('value');
      else progress.value = 0;
    }
    const hints = {
      starting: '正在加载网络和训练数据。切换页面不会中断任务。',
      running: '暂停会保留本轮进度。每轮完成评测后自动保存，训练期间仍可分析盘面。',
      pausing: '正在等待当前对局、换座组或更新步骤结束。',
      paused: '本轮进度保留在内存中，点击继续训练即可恢复。请保持本机服务运行。',
      finishing: '完成当前轮的评测并保存检查点后停止，不再开始下一轮。',
      stopping: '等待正在计算的任务结束，已保存的检查点会保留。',
      stopped: p?.stage === 'saved' ? '本轮已保存。可修改参数后继续训练。'
        : '已放弃本轮未保存的进度。' + (job.checkpoint ? '下次从最近的检查点继续。' : '下次从初始权重重新开始。'),
      completed: '本次训练已保存。可在右侧选择最新或晋级模型，载入后用于搜索。'
    };
    byId('job-hint').textContent = hints[job.state] ??
      '每组换座打两局，分别对阵基线和晋级模型。每轮自动读取样本库，手动样本上限设为 0 可关闭混合。';
    showError(job.error || job.unavailable);
    controls();
    if (saved) {
      refreshHistory();
      document.dispatchEvent(new Event('training-saved'));
    }
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (!document.hidden && (!panel.hidden || job?.active)) refresh(!job?.active);
      else schedule();
    }, job?.active ? 1000 : 10000);
  }

  async function refresh(full = true) {
    if (reading || changing) return schedule();
    reading = true;
    const current = version;
    try {
      const next = await request('training/status');
      if (current !== version) return;
      render(next);
      if (full || (!panel.hidden && usable == null)) {
        refreshHistory();
        usable = (await request('samples')).usable;
        budget();
      }
    } catch (e) {
      if (current === version) showError('刷新失败，' + e.message);
    } finally {
      reading = false;
      schedule();
    }
  }

  async function send(op, payload = { id: job.id }) {
    if (changing) return;
    changing = true;
    version++;
    controls();
    try {
      render(await request('training/' + op, payload));
    } catch (e) {
      showError(e.message);
    } finally {
      changing = false;
      controls();
      schedule();
    }
  }

  form.addEventListener('input', budget);
  form.addEventListener('invalid', event => {
    const details = event.target.closest('details');
    if (details) details.open = true;
  }, true);
  form.addEventListener('submit', event => {
    event.preventDefault();
    if (!job || job.active || start.disabled) return;
    send('start', { resume: job.checkpoint, settings: settings() });
  });
  for (const name of Object.keys(presets)) byId('job-' + name).addEventListener('click', () => fill(presets[name]));
  pause.addEventListener('click', () => send(job.state === 'paused' ? 'resume' : 'pause'));
  finish.addEventListener('click', () => send('finish'));
  stop.addEventListener('click', () => {
    if (confirm('终止会放弃本轮尚未保存的进度，保留已完成轮次。要保留本轮请选「本轮保存后停止」。确认终止？')) send('stop');
  });
  byId('training-refresh').addEventListener('click', () => refresh());
  new MutationObserver(() => { if (!panel.hidden) refresh(); }).observe(panel, { attributeFilter: ['hidden'] });
  document.addEventListener('visibilitychange', () => { if (!document.hidden && !panel.hidden) refresh(); });
  refresh(false);
}
