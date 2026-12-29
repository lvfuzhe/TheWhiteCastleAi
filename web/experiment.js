const el = id => document.getElementById(id);
const percent = value => (100 * value).toFixed(1) + "%";
const stages = {loading:"载入模型",play:"自博弈",update:"参数更新",baseline:"对启发式",champion:"换座评测",save:"保存中",saved:"已保存",match:"交叉评测"};
function render(s) {
  for (const group of ["A","B"]) {
    const id = group.toLowerCase();
    let games = s.counts?.[group] || 0;
    if (s.job === group) games = (s.epoch-1)*500 + (s.stage === "loading" ? 0 : s.stage === "play" ? s.done : 500);
    el(id).textContent = games.toLocaleString() + " / 2,500 局";
    el("p"+id).value = games;
    el("t"+id).textContent = "已保存轮次耗时 " + ((s.seconds?.[group] || 0)/60).toFixed(1) + " 分钟";
  }
  const phase = s.pausing ? "等待暂停" : s.running ? "运行中" : s.error ? "中断" : s.job ? "已停止" : "待启动";
  el("state").textContent = s.complete ? "实验完成" : phase + (s.job ? ` · ${s.job} · ${stages[s.stage] || s.stage} ${s.done}/${s.target}` : "");
  el("start").disabled = !!(s.running || s.complete);
  el("pause").disabled = !s.running || s.pausing;
  el("error").textContent = s.error || "";
  el("results").replaceChildren();
  for (const n of [64,0]) for (const pair of ["A vs 69","B vs 69","B vs A"]) {
    const key = pair + " · " + n;
    const r = s.results?.[key];
    const row = el("results").insertRow();
    for (const value of [key,...(r ? [percent(r.winRate),r.paired95.map(percent).join(" – "),r.meanMargin.toFixed(2)] : ["待评测","—","—"])])
      row.insertCell().textContent = value;
  }
}
let timer;
async function refresh(action = "") {
  clearTimeout(timer);
  try {
    const response = await fetch("/api/experiment"+action,{method:action ? "POST":"GET",cache:"no-store"});
    const data = await response.json();
    if (!response.ok) throw Error(data.error);
    render(data);
    if (action === "/start") el("start").disabled = true;
  } catch (e) {
    el("error").textContent = e.message;
  } finally {
    clearTimeout(timer);
    timer = setTimeout(refresh, 3000);
  }
}
el("start").onclick = () => refresh("/start");
el("pause").onclick = () => refresh("/pause");
refresh();
