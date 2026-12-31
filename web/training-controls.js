import { performanceText } from './devices.js';

const byId = id => document.getElementById(id);
const count = n => n == null ? '—' : n.toLocaleString('zh-CN');
const states = {
  idle: '待开始', starting: '启动中', running: '训练中', pausing: '正在暂停',
  paused: '已暂停', finishing: '本轮后停止', stopping: '正在终止',
  stopped: '已停止', completed: '已完成', failed: '训练出错'
};
const stages = {
  waiting: ['等待采样', '局'], uploaded: ['已回传，等待任务', '局'], generate: ['生成数据包', '局'], import: ['复盘导入对局', '局'],
  play: ['自博弈', '局'], update: ['网络更新', '次'], baseline: ['对基线评测', '组'],
  frozen: ['专项冻结对手', '组'], champion: ['晋级评测', '组'], save: ['保存检查点', '次'], saved: ['已保存', '次']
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
  const games = form.elements.games, target = form.elements.targetGames;
  const { mode, source, workers, simulations } = form.elements;
  const options = byId('job-training-options');
  const inputs = [...options.querySelectorAll('input')];
  const { address, port, token, packetSize } = form.elements;
  const hosting = () => mode.value === 'host';
  const { lanMode, follow, backlog } = form.elements;
  const live = () => hosting() && lanMode.value === 'live';
  const joining = () => mode.value === 'join';
  const generating = () => mode.value === 'generate';
  const importing = () => ['offline', 'mixed'].includes(mode.value);
  const limit = () => job.offlineGames * (mode.value === 'mixed' ? 2 : 1);
  const files = byId('job-files');
  let imported = '';
  const start = byId('job-start'), pause = byId('job-pause');
  const finish = byId('job-finish'), stop = byId('job-stop');
  const progress = byId('job-progress');
  const error = byId('job-error');
  let job, changing = false, reading = false, timer;
  let version = 0;

  function showError(message) {
    error.textContent = message ?? '';
    error.hidden = !message;
  }

  function budget() {
    if (!job) return;
    const sampling = generating() || (hosting() && !live()) || joining();
    byId('lan-training').hidden = !hosting();
    byId('lan-follow').hidden = !live();
    backlog.min = Math.min(target.valueAsNumber, games.valueAsNumber) || 1;
    options.hidden = sampling;
    for (const input of inputs) input.disabled = sampling;
    const { boardSeed, boardCount, boardLimit } = form.elements;
    const supportsCourse = live() || mode.value === 'local';
    const course = supportsCourse && boardSeed.valueAsNumber > 0;
    const distributed = live() && course;
    byId('lan-backlog').hidden = backlog.disabled = !live() || distributed;
    packetSize.max = distributed ? 20 : 100;
    if (distributed && packetSize.valueAsNumber > 20) packetSize.value = 20;
    boardSeed.closest('label').hidden = boardSeed.disabled = !supportsCourse;
    boardCount.closest('label').hidden = boardCount.disabled = !course;
    boardLimit.closest('label').hidden = boardLimit.disabled = !course || boardCount.valueAsNumber > 1;
    form.elements.evalGames.min = course ? Math.max(1, boardCount.valueAsNumber || 1) : 1;
    byId('lan-fields').hidden = address.disabled = port.disabled = !hosting() && !joining();
    byId('lan-batch').hidden = packetSize.disabled = !hosting();
    byId('lan-code').hidden = token.disabled = !joining();
    for (const field of [target, simulations]) field.closest('label').hidden = field.disabled = joining();
    workers.closest('label').hidden = workers.disabled = hosting() && !live();
    form.elements.lr.setCustomValidity(form.elements.lr.valueAsNumber <= 0 ? '学习率须大于 0' : '');
    byId('job-model').hidden = !generating() && !hosting();
    byId('job-round-size').hidden = games.disabled = sampling;
    byId('job-import').hidden = !importing();
    byId('job-total-label').textContent = hosting() ? '全网新增采样局数' : generating() ? '生成总局数' : '本次追加总局数';
    byId('job-import-info').textContent = imported + (job.active ? '' :
      '待训练 ' + count(job.offlineGames) + ' 局 · 本次最多 ' + count(limit()) + ' 局。导入对局沿用包内搜索次数，本机设置仅影响本机自博弈和评测。');
    if (live()) {
      const rounds = Math.ceil(target.valueAsNumber / games.valueAsNumber);
      byId('job-budget').textContent = '本批共 ' + count(rounds) + ' 轮，凑齐每轮局数自动训练，末轮使用余数。' +
        (course ? '主机逐轮下发盘面，每包最多 20 局。评测期间采样机等待，请使用同版本客户端。' :
          '积压包含已分配的对局。') + '训练从' +
        (job.checkpoint ? '当前检查点继续。' : '服务启动模型开始。') + '仅用于可信局域网，传输未加密。';
      return;
    }
    if (hosting() || joining()) {
      byId('job-budget').textContent = hosting()
        ? '填写本机局域网地址。采集机自动领取任务，回传后按种子去重。仅在可信网络使用，数据传输未加密。'
        : '填写主机地址和配对码。自动下载模型，按主机指定的搜索次数采样并回传。仅用于可信局域网。';
      return;
    }
    if (generating()) {
      byId('job-budget').textContent = '每 100 局保存一包，末包保留余数。输出目录 ' + job.exports;
      return;
    }
    const total = target.valueAsNumber, size = games.valueAsNumber;
    const rounds = Math.ceil(total / size);
    const text = total && size && games.validity.valid && target.validity.valid
      ? '共 ' + count(rounds) + ' 轮 · 末轮 ' + count(total % size || size) + ' 局 · 另评测 ' +
        count(rounds * (course ? 8 : 4) * form.elements.evalGames.valueAsNumber) + ' 局'
      : '请填写有效的追加总局数和每轮局数';
    const offline = importing() ? ' · 导入 ' + count(Math.ceil(total / (mode.value === 'mixed' ? 2 : 1))) + ' 局' : '';
    const hint = course && boardCount.valueAsNumber === 1 && boardLimit.valueAsNumber > 0
      ? ' · 自动换盘需至少 500 局，每个对手至少 16 组，连续 3 轮达标。到上限也会换盘。' : '';
    byId('job-budget').textContent = text + offline + hint;
  }

  function controls() {
    const active = job?.active;
    const paused = job?.state === 'paused';
    const stopping = job?.state === 'stopping';
    const ending = job?.state === 'finishing';
    fields.disabled = !job || active || changing || Boolean(job?.lan);
    byId('lan-close').disabled = changing;
    byId('lan-close').hidden = Boolean(active);
    byId('lan-close').textContent = job?.lan?.live ? '关闭采样端口' : '结束采样并查看待训练对局';
    start.hidden = Boolean(active || job?.lan);
    start.disabled = fields.disabled || Boolean(job?.unavailable);
    start.textContent = live() ? '发布并自动训练' : hosting() ? '发布采样任务' : joining() ? '加入采样' : generating() ? '生成数据包' : job?.checkpoint ? '继续训练' : '开始训练';
    finish.textContent = generating() ? '本包保存后停止' : '本轮保存后停止';
    pause.hidden = finish.hidden = !active || joining();
    stop.hidden = !active;
    pause.disabled = finish.disabled = changing || stopping || ending || job?.state === 'pausing';
    stop.disabled = changing || stopping;
    pause.textContent = paused ? '继续训练' : '暂停训练';
    pause.dataset.resume = String(paused);
  }

  function render(next) {
    // Polls must not overwrite a new configuration being edited after a run.
    const closed = job?.lan && !next.lan;
    const closedCourse = closed && job.lan.courseMode;
    const reset = !job || closed || Boolean(job.lan) !== Boolean(next.lan) || job.id !== next.id || (next.active && !job.active);
    const stopped = !next.active && ['stopped', 'failed'].includes(next.state) && (reset || job.active);
    const saved = job?.active && (!next.active || (next.progress?.round ?? 0) > (job.progress?.round ?? 1));
    job = next;
    const names = { latest: '最新模型', best: '晋级模型', initial: '服务启动模型' };
    const selected = source.value;
    source.replaceChildren(...job.models.map(id => new Option(names[id], id)));
    if (job.models.includes(selected)) source.value = selected;
    const p = job.progress;
    if (reset || stopped) {
      mode.value = job.lan || closedCourse ? 'host' : closed ? 'offline' : job.mode;
      byId('lan-addresses').replaceChildren(...job.addresses.map(ip => new Option(ip, ip)));
      if (job.lan) {
        address.value = job.lan.address;
        port.value = job.lan.port;
        packetSize.value = job.lan.batch;
        lanMode.value = job.lan.live ? 'live' : 'collect';
        follow.value = job.lan.follow;
        if (job.lan.live) backlog.value = job.lan.backlog;
        source.value = job.lan.model;
      }
      if (job.active) token.value = '';
      workers.value = job.settings.workers;
      simulations.value = job.lan?.simulations ?? job.settings.simulations;
      if (!generating()) games.value = job.settings.games;
      else if (!games.value) games.value = 500;
      for (const input of inputs) input.value = job.settings[input.name];
      if (closedCourse) courseDefaults();
      const savedRounds = stopped && p ? p.round - (p.stage === 'saved' ? 0 : 1) : 0;
      const remaining = job.settings.targetGames - savedRounds * job.settings.games;
      target.value = job.lan?.target ?? (closed && !closedCourse ? Math.min(limit() || 1, 1000000)
        : remaining > 0 ? remaining : job.settings.targetGames);
      budget();
    }
    const hardware = job.devices.map(name => name.toUpperCase()).join(' / ') || '未检测到 PyTorch';
    byId('job-performance').textContent = p ? performanceText(p)
      : '可用设备 ' + hardware + ' · 自动训练优先使用 ' + (job.devices[0]?.toUpperCase() ?? '—');
    const warning = byId('job-device-warning');
    warning.textContent = [p?.deviceWarning, p?.inferenceWarning].filter(Boolean).join(' ');
    warning.hidden = !warning.textContent;
    byId('training-tab').dataset.active = String(job.active || Boolean(job.lan));
    byId('job-state').textContent = job.mode === 'generate' && job.state === 'running' ? '生成中' : states[job.state];
    byId('job-state').dataset.state = job.state;
    byId('job-source').textContent = '目录 · ' + job.directory;
    if (p) {
      const [name, unit] = stages[p.stage];
      byId('job-phase').textContent = '第 ' + p.epoch + ' 代 · ' + name +
        (p.course ? ' · 课程盘面 ' + p.course.board : '');
      byId('job-count').textContent = '第 ' + p.round + ' / ' + job.settings.epochs + ' 轮 · ' +
        (p.stage === 'saved' ? '累计 ' + count(p.totalGames) + ' 局' : count(p.done) + ' / ' + count(p.target) + ' ' + unit);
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
      stopped: p?.stage === 'saved' ? '本轮已保存。可调整局数后继续训练。'
        : '已放弃本轮未保存的进度。' + (job.checkpoint ? '下次从最近的检查点继续。' : '下次从初始权重重新开始。'),
      completed: '本次训练已保存。可在右侧选择最新或晋级模型，载入后用于搜索。'
    };
    byId('job-hint').textContent = hints[job.state] ??
      '每轮按新增决策数动态更新，评测后保存。达到追加局数后自动停止。';
    if (job.mode === 'generate' && (job.active || job.state === 'completed')) {
      byId('job-hint').textContent = '仅生成对局，已完成的包可复制到训练电脑。目录 ' + job.exports;
    }
    byId('lan-status').hidden = !job.lan;
    byId('lan-pair').value = job.lan?.token ?? '';
    if (job.lan) {
      const lan = job.lan;
      byId('lan-endpoint').textContent = lan.address + ':' + lan.port + ' · 第 ' + lan.epoch + ' 代';
      const counts = '采样中 ' + lan.workers + ' 台 · 已分配未回传 ' + count(lan.assigned) +
        ' 局';
      byId('lan-summary').textContent = counts + (lan.live
        ? ' · 已回传 ' + count(lan.done) + ' / ' + count(lan.target) + ' 局 · 已训练 ' + count(lan.trained) +
          ' 局 · 积压 ' + count(lan.done - lan.trained + lan.assigned) + ' / ' + count(lan.backlog)
        : ' · 待训练共 ' + count(job.offlineGames) + ' 局');
      if (lan.courseMode) {
        const c = lan.course, r = lan.lastCourse;
        const panel = byId('lan-summary');
        panel.textContent += ' · 平均 ' + lan.gamesPerMinute + ' 局/分钟';
        if (c) panel.textContent += ' · 第 ' + (c.index + 1) + ' 阶段 · 盘面 ' + c.board +
          (c.count > 1 ? ' 起共 ' + c.count + ' 盘' : '') +
          ' · 已掌握 ' + (r?.mastered ?? c.mastered) + ' 盘';
        if (r) panel.textContent += ' · 上轮盘面 ' + r.board + ' 累计 ' + r.games + ' 局 · 连续达标 ' +
          r.streak + ' 轮 · 对基线 ' + (100 * r.baseline.winRate).toFixed(1) + '% · 对冻结模型 ' +
          (100 * r.frozen.winRate).toFixed(1) + '% · 均分 ' + r.frozen.meanScore.toFixed(1);
      }
      if (lan.live) {
        if (job.state === 'completed') byId('job-hint').textContent = '采样与训练完成，可以关闭采样端口。';
        else if (job.state === 'running' && p?.stage === 'waiting') byId('job-hint').textContent = '等待本轮对局，已回传数据自动入队。';
      } else {
        byId('job-state').textContent = lan.done === lan.target ? '采样完成' : '分发中';
        byId('job-phase').textContent = '局域网采样';
        byId('job-count').textContent = count(lan.done) + ' / ' + count(lan.target) + ' 局已合并';
        byId('job-hint').textContent = '结束采样后可手动启动训练。已合并的对局会保留。';
        progress.max = lan.target;
        progress.value = lan.done;
      }
    } else if (job.mode === 'join' && (job.active || job.state === 'completed')) {
      byId('job-state').textContent = job.active ? '采集中' : '采集完成';
      byId('job-count').textContent = p ? '本机累计 ' + count(p.totalGames) + ' 局' : '正在连接主机…';
      byId('job-hint').textContent = '每包自动回传，副本保存在 ' + job.exports;
    }
    budget();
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
    }, job?.active || job?.lan ? 1500 : 10000);
  }

  async function refresh(full = true) {
    if (reading || changing) return schedule();
    reading = true;
    const current = version;
    try {
      const next = await request('training/status');
      if (current !== version) return;
      render(next);
      if (full) refreshHistory();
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
  function courseDefaults() {
    if (!live() || !(form.elements.boardSeed.valueAsNumber > 0)) return;
    follow.value = 'latest';
    if (job.models.includes('latest')) source.value = 'latest';
  }
  form.elements.boardSeed.addEventListener('change', courseDefaults);
  lanMode.addEventListener('change', courseDefaults);
  mode.addEventListener('change', () => {
    if (hosting()) {
      address.value = job.addresses[0] ?? '';
      if (job.models.includes('best')) source.value = 'best';
      courseDefaults();
    }
    if (joining()) address.value = '';
    if (generating()) target.value = 100;
    else if (importing()) target.value = Math.min(limit() || 1, 1000000);
    else target.value = 15000;
    budget();
    controls();
  });
  byId('job-upload').addEventListener('click', () => files.click());
  files.addEventListener('change', async () => {
    if (!files.files.length || changing || job.active) return;
    changing = true;
    version++;
    controls();
    showError('');
    let added = 0;
    try {
      for (const file of files.files) {
        imported = '校验 ' + file.name + '… ';
        budget();
        const response = await fetch('/api/training/import', { method: 'POST', body: file });
        const data = await response.json();
        if (!response.ok) throw new Error(file.name + ' · ' + data.error);
        added += data.added;
        job.offlineGames = data.available;
      }
    } catch (e) {
      showError(e.message);
    } finally {
      imported = '本批新增 ' + count(added) + ' 局 · ';
      target.value = Math.min(limit() || 1, 1000000);
      files.value = '';
      changing = false;
      budget();
      controls();
    }
  });
  byId('lan-pair').addEventListener('click', event => event.target.select());
  byId('lan-close').addEventListener('click', () => {
    if (job.lan.done === job.lan.target || confirm('结束后未回传的任务将失效，已合并的对局会保留。确定结束？')) {
      send('lan/close', {});
    }
  });
  form.addEventListener('submit', event => {
    event.preventDefault();
    if (!job || job.active || start.disabled) return;
    const network = { address: address.value.trim(), port: port.valueAsNumber };
    if (hosting()) {
      const training = live() ? { live: true, follow: follow.value, backlog: backlog.disabled ? games.valueAsNumber : backlog.valueAsNumber,
        resume: job.checkpoint, settings: { games: games.valueAsNumber, workers: workers.valueAsNumber,
          ...Object.fromEntries(inputs.filter(input => !input.disabled).map(input => [input.name, input.valueAsNumber])) } } : {};
      send('lan/open', { ...network, ...training, batch: packetSize.valueAsNumber, model: source.value, targetGames: target.valueAsNumber,
        simulations: simulations.valueAsNumber });
      return;
    }
    if (joining()) {
      send('start', { ...network, mode: 'join', token: token.value, resume: job.checkpoint,
        settings: { workers: workers.valueAsNumber } });
      return;
    }
    send('start', { mode: mode.value, model: source.value, resume: job.checkpoint, settings: {
      games: generating() ? 100 : games.valueAsNumber, targetGames: target.valueAsNumber,
      ...Object.fromEntries(inputs.filter(input => !input.disabled && input.validity.valid && input.value).map(input => [input.name, input.valueAsNumber])),
      workers: workers.valueAsNumber, simulations: simulations.valueAsNumber
    } });
  });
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
