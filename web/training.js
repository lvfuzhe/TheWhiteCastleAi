import { element } from './ui.js';
import { performanceText } from './devices.js';
import { initTraining } from './training-controls.js';

const byId = id => document.getElementById(id);
const selector = byId('training-epoch');
const count = n => n == null ? '—' : n.toLocaleString('zh-CN');
const number = n => Number.isFinite(n) ? n.toFixed(3) : '—';
const percent = n => Number.isFinite(n) ? (n * 100).toFixed(1) + '%' : '—';

export function showModel(mode, info) {
  const label = byId('model-info');
  label.hidden = mode !== 'model';
  if (label.hidden) return;
  if (!info) {
    label.textContent = '搜索存档未记录模型代数';
    return;
  }
  const kind = info.kind === 'linear' ? '线性模型' : '策略价值网络';
  label.textContent = '当前权重 · ' + kind + ' · 第 ' + count(info.epoch) + ' 代 · 训练 ' + count(info.totalGames) + ' 局';
}

const ink = '#266651', red = '#ac492c';
let rows = [];
const plots = [
  { title: '训练损失', series: [['总损失', row => row.loss, ink]] },
  { title: '换座胜率', rate: true, series: [
    ['对基线', row => row.baseline.winRate, ink],
    ['对晋级模型', row => row.champion.winRate, red]
  ] },
  { title: '网络预测', rate: true, series: [
    ['归一化策略熵', row => row.baseline.normalizedEntropy, ink],
    ['胜负准确率', row => row.baseline.valueAccuracy, red]
  ] }
];

function svgElement(tag, attributes, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text != null) node.textContent = text;
  return node;
}

function plot({ title, series, rate }, selected) {
  const fmt = rate ? percent : number;
  const heading = element('div', 'training-legend', element('strong', '', title));
  const figure = element('div', 'training-plot', heading);
  const values = series.flatMap(([, read]) => rows.map(read)).filter(Number.isFinite);
  if (!values.length) {
    figure.append(element('p', '', '该指标从新版评测开始记录。'));
    return figure;
  }
  const low = rate ? 0 : Math.floor(Math.min(...values) * 10) / 10;
  const high = rate ? 1 : Math.max(low + 0.1, Math.ceil(Math.max(...values) * 10) / 10);
  const svg = svgElement('svg', { viewBox: '0 0 450 124', role: 'img', 'aria-label': title + '趋势' });
  const x = i => rows.length === 1 ? 243 : 51 + i * 383 / (rows.length - 1);
  const y = value => 96 - (value - low) / (high - low) * 84;
  for (const value of [low, (low + high) / 2, high]) {
    svg.append(svgElement('line', { x1: 51, x2: 434, y1: y(value), y2: y(value), stroke: '#dedbcf' }),
      svgElement('text', { x: 45, y: y(value) + 4, 'text-anchor': 'end' },
        rate ? Math.round(value * 100) + '%' : value.toFixed(2)));
  }
  for (const i of new Set([0, Math.floor(rows.length / 2), rows.length - 1])) {
    svg.append(svgElement('text', { x: x(i), y: 116, 'text-anchor': 'middle' }, rows[i].epoch));
  }
  svg.append(svgElement('line', { x1: x(selected), x2: x(selected), y1: 8, y2: 99, stroke: '#867b60', 'stroke-dasharray': '3 3' }));
  for (const [label, read, color] of series) {
    const legend = element('span', '', label + ' ' + fmt(read(rows[selected])));
    legend.style.color = color;
    heading.append(legend);
    let path = '', start = true;
    rows.forEach((row, i) => {
      const value = read(row);
      if (!Number.isFinite(value)) {
        start = true;
        return;
      }
      path += (start ? 'M' : 'L') + x(i) + ' ' + y(value);
      start = false;
      const point = svgElement('circle', { cx: x(i), cy: y(value), r: i === selected ? 4 : 2, fill: color });
      point.append(svgElement('title', {}, '第 ' + row.epoch + ' 代 · ' + label + ' ' + fmt(value)));
      svg.append(point);
    });
    svg.append(svgElement('path', { d: path, fill: 'none', stroke: color, 'stroke-width': 1.8, 'pointer-events': 'none' }));
  }
  svg.addEventListener('click', event => {
    const px = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse()).x;
    selector.selectedIndex = Math.max(0, Math.min(rows.length - 1, Math.round((px - 51) / 383 * (rows.length - 1))));
    render();
  });
  figure.append(svg);
  return figure;
}

function render() {
  const index = selector.selectedIndex;
  const row = rows[index];
  byId('training-config').textContent = '累计 ' + count(row.totalGames) + ' 局 · 每步 ' + row.simulations +
    ' 次搜索 · 学习率 ' + (row.lr ?? '—') + (row.device ? ' · ' + performanceText(row) : '');
  byId('training-charts').replaceChildren(...plots.map(spec => plot(spec, index)));
  const c = row.course;
  if (c) {
    const state = { fixed: '锁定', training: '训练中', mastered: '已达标', limit: '到上限，未达标' };
    const opening = c.settings.boardCount > 1 ? c.settings.boardCount + ' 盘轮换' : '专项评测盘 ' + c.board;
    byId('training-config').textContent += ' · ' + opening + ' · ' + state[c.status] +
      ' · 累计训练 ' + count(c.games) + ' 局 · 连续达标 ' + c.streak + ' 轮 · 已掌握 ' + c.mastered +
      ' 盘 · 对基线 ' + percent(c.baseline.winRate) + ' · 对冻结模型 ' + percent(c.frozen.winRate) +
      ' · 均分 ' + number(c.frozen.meanScore) + ' · 末 20% 均分 ' + number(c.frozen.bottom20Score) +
      ' · 深搜复核 ' + count(c.frozen.reviewed) + ' 步 · 估计胜率损失 ' + percent(c.frozen.winRegret);
  }
  const stats = row.baseline;
  const opponent = row.opponentEpoch ?? rows[index - 1]?.best ?? 0;
  byId('training-detail').textContent = '对基线 ' + stats.wins + '/' + stats.games + ' 胜 · 对第 ' +
    opponent + ' 代 ' + row.champion.wins + '/' + row.champion.games + ' 胜 · ' +
    (row.best === row.epoch ? '本代晋级' : '保留第 ' + row.best + ' 代') +
    (stats.predictions ? '。预测 ' + count(stats.predictions) + ' 次 · 策略熵 ' + number(stats.policyEntropy) +
      ' nat · Brier 分数 ' + number(stats.brier) + '（越低越好）' : '');
}

async function refresh() {
  const button = byId('training-refresh');
  if (button.disabled) return;
  button.disabled = true;
  const status = byId('training-status');
  try {
    const response = await fetch('/api/training');
    if (!response.ok) throw new Error();
    const data = await response.json();
    const following = selector.selectedIndex === rows.length - 1;
    const previous = selector.value;
    rows = data.rows;
    const last = rows.at(-1);
    byId('training-plots').hidden = !last;
    if (!last) {
      status.textContent = '完成第一轮训练后，将在这里显示训练损失和胜率。';
      return;
    }
    status.textContent = data.directory + ' · 最新第 ' + last.epoch + ' 代 · 共 ' +
      count(last.totalGames) + ' 局 · 晋级模型第 ' + last.best + ' 代';
    selector.replaceChildren(...rows.map(row => new Option('第 ' + row.epoch + ' 代', row.epoch)));
    selector.value = following ? last.epoch : previous;
    if (selector.selectedIndex < 0) selector.selectedIndex = rows.length - 1;
    render();
  } catch {
    status.textContent = '无法读取训练日志，请检查 metrics.jsonl 后刷新。';
  } finally {
    button.disabled = false;
  }
}

selector.addEventListener('change', render);
initTraining(refresh);
