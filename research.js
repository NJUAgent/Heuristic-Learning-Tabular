'use strict';
const H=window.PAPER
const rowsOf=k=>H[k].rows
const numeric=x=>Number(String(x).replace(/[,%×]/g,'').replace('−','-'))
let field='tabular',area='arena',langTask=8,game=26,loss='MAE',textMetric=2,pickedTask=0
const domains=()=>[
 ['tabular','table',T('表格预测','Tabular prediction')],
 ['robotics','robot',T('机器人控制','Robot control')],
 ['language','speech',T('语言识别','Language ID')],
 ['forecast','series',T('时间序列','Forecasting')],
 ['atari','pad','Atari']
]
const languageNames=['WiLI-2018','CommonLID','CommonLID Nano','DSL 2015 A','FLORES-200']
function sources(){
 return {
   tasks:['16, 18',T('逐任务成绩','Per-task scores')],
   leaderboard:['4',T('联合排名','Joint leaderboard')],
   pools:['17',T('按任务类型汇总','Task pools')],
   t20:['20',T('成对比较','Paired comparisons')],
   timing:['5',T('CPU 计时','CPU timings')],
   kaggle:['2',T('交易欺诈检测','Fraud detection')],
   t3:['3',T('欺诈检测消融','Fraud ablations')],
   t6:['6',T('机器人成功率','Robot success rates')],
   t7:['7','ManiSkill'],
   t31:['31','LIBERO-PRO'],
   t32:['32','Robosuite'],
   t33:['33',T('ManiSkill 回报','ManiSkill returns')],
   t34:['34',T('观测噪声','Observation noise')],
   ...Object.fromEntries(languageNames.map((n,i)=>['t'+(8+i),[String(8+i),n]])),
   t35:['35',T('单个语言识别程序','Exported language programs')],
   t13:['13',T('多变量预测','Multivariate forecasts')],
   t14:['14',T('Atari 游戏回报','Atari game returns')]
 }
}
function resultKey(){
 return field==='tabular'?(area==='arena'?'tasks':'kaggle'):field==='robotics'?'t6':field==='language'?'t'+langTask:field==='forecast'?'t13':'t14'
}
function researchHeader(){
 $('#intro').textContent=T('大语言模型分析预测误差和控制失败的原因，改写程序。符号回归搜索公式并拟合常数，验证结果和运行成本决定保留哪些改动。','A language model rewrites programs in response to errors. Symbolic regression fits formulas. Validation scores and runtime costs guide which changes to keep.')
 $('#results-title').textContent=T('论文实验','Experiments')
 $('#domains').setAttribute('aria-label',T('实验方向','Research domains'))
 $('#all-results').innerHTML=ico('table')+T('全部数据表','All data tables')
 $('#all-results').onclick=()=>dataDialog(resultKey())
 $('#demo-title').textContent=T('互动演示','Interactive demos')
 $('#demotext').textContent=T('调整输入，查看输出和对应的 Python 代码。论文程序、附录公式与教学仿真分别标注。','Adjust inputs and inspect the Python behind each output. Labels distinguish repository code, formulas from the appendices and teaching examples.')
 showResults()
}
function studyRoute(){
 const [tag,section,which]=location.hash.slice(1).split('/')
 if(tag!=='results')return
 field=domains().some(d=>d[0]===section)?section:'tabular'
 area=which==='fraud'?'fraud':'arena'
 if(field==='language'){langTask=[8,9,10,11,12].includes(+which)?+which:8;textMetric=location.hash.endsWith('/f1')?3:2}
 if(field==='atari')game=which!==undefined&&Number.isInteger(+which)&&+which>=0&&+which<28?+which:26
 if(field==='forecast')loss=which==='mse'?'MSE':'MAE'
}
function resultHash(){
 const sub=({tabular:area,language:langTask,forecast:loss.toLowerCase(),atari:game})[field]
 return '#results/'+field+(sub===undefined?'':'/'+sub)+(field==='language'&&textMetric===3?'/f1':'')
}
function studyUpdate(replace=false){
 history[replace?'replaceState':'pushState']({},'',resultHash());showResults()
}
function showResults(){
 $('#domains').innerHTML=tabs(domains().map(([k,icon,txt])=>[k,ico(icon)+'<span class="long-name">'+txt+'</span><span class="short-name">'+({tabular:T('表格','Tabular'),robotics:T('机器人','Robots'),language:T('语言','Text'),forecast:T('时序','Series'),atari:'Atari'})[k]+'</span>']),field,'data-field')
 const views={tabular:()=>area==='arena'?arenaView():fraudView(),robotics:robotView,language:languageView,forecast:forecastView,atari:atariView}
 $('#experiments').innerHTML=views[field]()
 if(field==='tabular'&&area==='arena')bindRanks()
 if(field==='atari')$('#game').onchange=e=>{game=+e.target.value;studyUpdate(true);$('#game').focus({preventScroll:true})}
}
function plotTabs(a,active,name){return `<div class="switcher">${tabs(a,active,name)}</div>`}
function taskJump(key,label){return `<button class="subtle" data-jumpdemo="${key}">${ico('code')}${label}</button>`}
function dataLink(key,label){return `<button class="sheet" data-sheet="${key}">${ico('table')}${label||T('展开数据表','View data table')}</button>`}
function panel(o){
 return `<div class="study">
 <div class="summary"><div class="kicker">${o.tag}</div><h3>${o.title}</h3><p>${o.info}</p>
 <dl>${o.metrics.map(([label,val])=>`<div><dt>${label}</dt><dd>${val}</dd></div>`).join('')}</dl>
 <div class="study-links">${dataLink(o.key,o.link)}${o.more||''}</div></div>
 <div class="viz"><div class="charthead"><h4>${o.chart}</h4>${o.toggle||''}</div>${o.content}</div>
 </div><div class="context"><p>${o.context}</p>${o.extra||''}</div>`
}
const tabChoice=()=>plotTabs([['arena','TabArena-Lite'],['fraud','Kaggle S6E11']],area,'data-area')
const arenaTasks=rowsOf('tasks').slice().sort((a,b)=>['Binary','Multiclass','Regression'].indexOf(a[2])-['Binary','Multiclass','Regression'].indexOf(b[2])||+a[11]-b[11])
function arenaView(){
 const names=[T('二分类','Binary'),T('多分类','Multiclass'),T('回归','Regression')]
 const bars=arenaTasks.map((r,i)=>`<button aria-label="${esc(r[1])} · #${r[11]}" data-rank="${i}" style="--height:${(109-r[11])/108*100}%" class="r-${r[2]}" tabindex="${i===pickedTask?'0':'-1'}"><span></span></button>`).join('')
 const grid=[1,28,55,82,109].map((r,i)=>`<div class="rank-line" style="top:${i*25}%"><b>${r}</b></div>`).join('')
 const chart=`<div class="rankplot"><div class="plot-box">${grid}<div class="rankdots">${bars}</div></div>
 <div class="keyrow">${names.map((x,i)=>`<span>${x} · ${[30,8,13][i]}</span>`).join('')}</div></div><div class="rank-details" id="picked"></div>`
 return panel({
  tag:T('表 4、16–18 · 51 个数据集','Tables 4, 16–18 · 51 datasets'),title:'TabArena-Lite',
  info:T('每个数据集选出一个程序，与 108 个参照方法共同评估。程序在 5 项任务上进入前十，其中 Amazon Employee Access 排名第一。','One selected program per dataset competed with 108 reference methods. Five programs placed in the top ten, including first place on Amazon Employee Access.'),
  metrics:[['Elo','1407.7'],[T('综合排名','Overall rank'),'43 / 109'],[T('每千行耗时','Per 1K rows'),'68.2 ms']],
  chart:T('各数据集排名','Rank by dataset'),toggle:tabChoice(),content:chart,
  key:'tasks',link:T('51 项任务明细','51 task scores'),more:dataLink('leaderboard',T('方法排名','Leaderboard')),
  context:T('每个点代表一个数据集，越靠上排名越高。点选可查看成绩。耗时为全部 51 项任务的 CPU 热启动预测中位数。与调优集成版 LightGBM 和 CatBoost 的 Elo 差异区间均包含零。','Select a point to inspect a dataset. Higher positions indicate better ranks. Latency is the median warm CPU time over 51 tasks. Paired Elo intervals against tuned LightGBM and CatBoost ensembles both include zero.'),
  extra:`<button data-sheet="t20">${T('查看成对比较','Paired comparisons')}</button>`
 })
}
function bindRanks(){
 let dots=$$('[data-rank]')
 function pick(i){
  pickedTask=i;let r=arenaTasks[i]
  dots.forEach((el,n)=>{el.setAttribute('aria-pressed',String(n===i));el.tabIndex=n===i?0:-1})
  $('#picked').innerHTML=`<strong>${esc(r[1])}</strong><span>${r[3]} <b>${r[6]}</b></span><b>#${r[11]} / 109</b>`
 }
 dots.forEach((el,i)=>{
  el.onpointerenter=e=>{if(e.pointerType==='mouse')pick(i)}
  el.onclick=()=>pick(i)
  el.onkeydown=e=>{
   if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return
   e.preventDefault()
   const j=e.key==='Home'?0:e.key==='End'?50:Math.max(0,Math.min(50,i+(e.key==='ArrowLeft'?-1:1)))
   pick(j);dots[j].focus()
  }
 })
 pick(pickedTask)
}
function lines(rows){
 const high=Math.max(...rows.map(x=>numeric(x[1]))),low=Math.min(0,...rows.map(x=>numeric(x[1]))),base=100*(-low)/(high-low||1)
 return '<div class="chartrows">'+rows.map(([name,value,style=''])=>{
  const num=numeric(value),width=100*Math.abs(num)/(high-low||1)
  return `<div class="measure ${style}"><span>${esc(name)}</span><div class="rail"><i style="left:${num<0?base-width:base}%;width:${width}%"></i></div><strong>${esc(value)}</strong></div>`
 }).join('')+'</div>'
}
function fraudView(){
 const names=['Logistic regression','Minimal Golf','V4 · γ = 0','LightGBM','PySR-V3','GA2M','PySR-V4','TabPFN-4','Ensemble']
 const rows=rowsOf('kaggle')
 const dots=rows.map((r,i)=>`<div class="measure ${[1,4,6].includes(i)?'ours':''}"><span>${names[i]}</span><div class="rail"><i style="left:${(numeric(r[1])-.936)/.009*100}%"></i></div><strong>${r[1]}</strong></div>`).join('')
 return panel({
  tag:T('表 2–3 · 金融欺诈检测','Tables 2–3 · Fraud detection'),title:'Kaggle S6E11',
  info:T('从将 22 个权重压入 11 字节的 Minimal Golf，到结合查找表与符号表达式的 PySR-V4，不同的存储和推理预算对应不同的程序结构。','Minimal Golf encodes 22 weights in 11 bytes. Under a larger budget, PySR-V4 combines lookup tables and symbolic expressions in a NumPy predictor.'),
  metrics:[['V4 · ROC AUC','0.943881'],['PR AUC','0.51101'],[T('批量推理','Batch time'),'0.14 s']],
  chart:T('留出集 ROC AUC','Holdout ROC AUC'),toggle:tabChoice(),content:`<div class="chartrows fraudplot">${dots}<div class="measure axis"><span></span><div><span>0.936</span><span>0.945</span></div><b></b></div></div>`,
  key:'kaggle',more:taskJump('fraud',T('试用两个预测器','Try two predictors')),
  context:T('第 4 折含 139,992 条留出样本。计时使用另外 299,984 条测试记录。TabPFN-4 调用 API，本地程序使用 CPU。互动示例提供 Minimal Golf 和 PySR-V3。','Fold 4 contains 139,992 held-out rows. Timing uses a separate batch of 299,984 rows. TabPFN-4 uses an API and local models use CPU. The demo covers Minimal Golf and PySR-V3.'),
  extra:`<button data-sheet="t3">${T('查看消融实验','Ablation results')}</button>`
 })
}
function robotView(){
 const figures=rowsOf('t6').map(row=>`<div class="dual"><div>${row[0]}<span>+${numeric(row[5]).toFixed(2)} pp</span></div>${[3,4].map(k=>`<div class="pair"><div class="rail"><i style="width:${row[k]}%"></i></div><b>${row[k]}%</b></div>`).join('')}</div>`).join('')
 return panel({
  tag:T('表 6–7、31–34 · 闭环控制','Tables 6–7, 31–34 · Feedback control'),title:T('从失败轨迹改写控制器','Learning from failed episodes'),
  info:T('模型根据失败轨迹调整感知、动作切换和反馈规则，再拟合关节或动作修正项。ManiSkill 的 44 个终局任务中，35 项提升，7 项持平，2 项下降。','The search revises perception, action switching and feedback, then fits action corrections. On 44 ManiSkill final-success tasks, 35 improved, seven tied and two declined.'),
  metrics:[['ManiSkill','61.22%'],['LIBERO-PRO','73.68%'],['Robosuite','99.14%']],
  chart:T('任务成功率','Task success'),toggle:`<div class="keys"><span>${T('初始程序','Initial')}</span><span>LLM + SR</span></div>`,
  content:'<div class="pairs">'+figures+'</div>',key:'t6',more:taskJump('libero',T('试算关节修正量','Try the joint correction')),
  context:T('ManiSkill 按任务平均，LIBERO-PRO 和 Robosuite 按回合平均。提升以百分点（pp）计，涵盖程序改写和符号修正两部分。','ManiSkill averages across tasks. LIBERO-PRO and Robosuite average across episodes. Percentage-point changes (pp) include both program revisions and symbolic corrections.'),
  extra:`<button data-sheet="t34">${T('查看噪声测试','Observation noise')}</button>`
 })
}


function dropdown(id,labels,value,title){
 return `<select id="${id}" aria-label="${title}">${labels.map(([k,v])=>`<option value="${k}" ${k==value?'selected':''}>${esc(v)}</option>`).join('')}</select>`
}
function languageView(){
 const k=langTask-8,all=rowsOf('t'+langTask),ours=all.at(-1),demo=['wili','commonlid','commonlid','dsl','wili'][k]
 const comments=[
  T('识别 235 种语言的维基百科段落。与 LinearSVC 相比，准确率高 0.04 个百分点，存储占用低约四分之一，但预测耗时更长。','On Wikipedia passages in 235 languages, accuracy is 0.04 percentage points above LinearSVC. The programs use about a quarter less storage and take longer to predict.'),
  T('在 109 个网页语言标签上，模型两项分数都超过同条件训练的字符朴素贝叶斯，均低于 py3langid。部分低频语言被过度预测。','Across 109 web labels, both scores exceed the matched character naïve Bayes model and trail py3langid. Some rare languages are overpredicted.'),
  T('这一子集含 1,507 段文本和 101 个标签。程序的宏平均 F1 在表中最高，与 GPT-5 的成对差异区间包含零。','This subset has 1,507 texts and 101 labels. The program has the highest listed macro-F1, with a paired interval against GPT-5 that includes zero.'),
  T('区分 14 个近缘语言和地区变体。与字符朴素贝叶斯相比，每 1,000 条样本约少 62 次错误。','Across 14 closely related languages and regional varieties, the program makes about 62 fewer mistakes per 1,000 samples than character naïve Bayes.'),
  T('冻结 WiLI 程序后迁移到 122 种共同语言。准确率超过匹配训练条件的基线，低于两种公开预训练模型。','The frozen WiLI programs transfer to 122 shared languages. Accuracy exceeds the matched baselines and trails two public pretrained systems.')
 ]
 const options=dropdown('language-benchmark',languageNames.map((v,i)=>[i+8,v]),langTask,T('语言识别评测集','Language benchmark'))
 return panel({
  tag:T('表 8–12 · 语言识别','Tables 8–12 · Language identification'),title:options,info:comments[k],
  metrics:[[T('准确率','Accuracy'),ours[2]+'%'],['Macro-F1',ours[3]+'%'],[T('程序大小','Size'),ours[4]+' MB']],
  chart:T('文本分类表现','Classification scores'),
  toggle:plotTabs([['2',T('准确率','Accuracy')],['3','Macro-F1']],String(textMetric),'data-textmetric'),
  content:lines(all.map((r,i)=>[i===all.length-1?'Heuristic Learning':r[0],r[textMetric]+'%',i===all.length-1?'ours':''])),
  key:'t'+langTask,more:taskJump(demo,T('试算评分公式','Try a scoring term')),
  context:T('本文方法和匹配基线报告三次独立搜索的均值，公开模型沿用各自的评测设置。程序大小含查找表。','The method and matched baselines report means over three runs. Public models follow their own evaluation protocols. Program size includes lookup tables.'),
  extra:`<button data-sheet="t35">${T('单次导出结果','Individual programs')}</button>`
 })
}
function forecastView(){
 const a=rowsOf('t13'),b=a.at(-2),hl=a.at(-1),offset=loss==='MAE'?1:2
 const figures=['CityLearn','SUMO','GreenLight','Inventory'].map((name,i)=>{
   let j=i*2+offset
   const peak=Math.max(numeric(b[j]),numeric(hl[j]))
   return `<div class="dual"><div>${name}</div>${[b,hl].map(r=>`<div class="pair"><div class="rail"><i style="width:${numeric(r[j])/peak*100}%"></i></div><b>${r[j]}</b></div>`).join('')}</div>`
 }).join('')
 return panel({
  tag:T('表 13 · 给定动作序列','Table 13 · With recorded actions'),title:T('多变量时间序列预测','Multivariate forecasting'),
  info:T('大模型直接改写非神经程序，部分任务使用树模型。这个变体只运行外层搜索，未启用内层符号回归。四项任务的 MAE 均最低，SUMO 的 MSE 排第三。','The LLM revises non-neural programs, including trees, in an outer loop without inner symbolic regression. MAE is lowest on all four datasets. SUMO ranks third on MSE.'),
  metrics:[[T('MAE 最优','Lowest MAE'),'4 / 4'],[T('MSE 最优','Lowest MSE'),'3 / 4'],[T('每项搜索轮数','Rounds per task'),'100']],
  chart:T('标准化误差','Scaled errors'),toggle:plotTabs([['MAE','MAE'],['MSE','MSE']],loss,'data-loss'),
  content:`<div class="keys forecast-keys"><span>ActTime</span><span>Heuristic Learning</span></div><div class="pairs forecasts">${figures}</div>`,
  key:'t13',more:taskJump('load',T('教学示例','Teaching demo')),
  context:T('越低越好。每组条形单独缩放，误差按训练集标准差归一化。GreenLight 用 96 步历史预测 16 步，另外三项用 24 步预测 12 步。每项仅一次独立搜索。','Lower is better. Each pair has its own scale. Errors are normalized by training standard deviations. GreenLight uses 96 steps to predict 16, the others 24 to predict 12. One search per task.')
 })
}
function atariView(){
 const all=rowsOf('t14'),r=all[game],isH=game>=26
 const options=dropdown('game',[26,27,...Array.from({length:26},(_,i)=>i)].map(i=>[i,all[i][0]]),game,T('选择游戏或汇总指标','Game or summary statistic'))
 const chart=lines(r.slice(1).map((v,i)=>[['SPR','DIAMOND','OC-STORM','PPO','MuZero','DreamerV3','HL · p = 0','HL · p = 0.25'][i],v,i===6?'ours':i===7?'accent':'']))
 return panel({
  tag:T('表 14 · 26 款 Atari 游戏','Table 14 · 26 Atari games'),title:T('从灰度帧选择动作','Control from grayscale frames'),
  info:T('控制器从连续四帧 84 × 84 灰度图提取特征，使用两个符号预测器选择动作。每款游戏搜索 100 轮，测试时控制器固定，无需调用大语言模型。','Controllers use features from four 84 × 84 grayscale frames and two symbolic predictors. Each game gets 100 search rounds. Frozen controllers act without LLM calls.'),
  metrics:[['p = 0','310.5%'],['p = 0.25','199.1%'],[T('统计口径','Summary'),T('HNS 中位数','Median HNS')]],
  chart:isH?T('人类归一化得分','Human-normalized score'):T('单局平均回报','Mean episode return'),toggle:options,content:chart,key:'t14',link:T('26 款游戏对照表','All game scores'),
  context:T('p 表示重复上一动作的概率。p = 0 与 0.25 两组的起始延时也不同。前三个基线使用 10 万步，后三个使用 2 亿帧。本文候选评估每款游戏消耗的帧数中位数为 1,110 万，不能由此比较样本效率。','The two protocols vary both action repeat probability p and starting delay. The first three baselines use 100K steps, the next three 200M frames. Candidate evaluations used a median 11.1M frames per game. Budgets differ, precluding sample-efficiency claims.')
 })
}
function dataDialog(key){
 const s=sources()
 const bar=`<b>${T('论文数据表','Paper tables')}</b><a href="data/heuristic-learning-results.zip" download>${ico('folder')}${T('全部 CSV','All CSVs')}</a>${closeBtn()}`
 const sel=dropdown('sheet-choice',Object.entries(s).map(([k,v])=>[k,T('表 ','Table ')+v[0]+' · '+v[1]]),key,T('选择数据表','Select a table'))
 openDialog(bar,`<div class="browse">${sel}<input id="find-row" type="search" placeholder="${T('搜索表内内容','Filter rows')}" aria-label="${T('搜索表内内容','Filter rows')}"><button id="csv">${ico('save')}CSV</button></div><div class="scroll" id="matrix"></div><p id="matrix-note"></p>`,'tables')
 let order=-1,dir=1,result=[]
 function draw(){
  key=$('#sheet-choice').value
  const t=H[key],q=$('#find-row').value.toLowerCase().trim()
  result=t.rows.filter(r=>r.join(' ').toLowerCase().includes(q))
  if(order>=0)result.sort((a,b)=>{
   let x=a[order],y=b[order],u=numeric(x),v=numeric(y)
   if(x==null||x==='NR')return 1
   if(y==null||y==='NR')return -1
   return dir*(Number.isFinite(u)&&Number.isFinite(v)?u-v:String(x).localeCompare(String(y),'en',{numeric:true}))
  })
  const head=t.columns.map((c,i)=>`<th scope="col" aria-sort="${order!==i?'none':dir===1?'ascending':'descending'}"><button data-col="${i}">${esc(c)}${i===order?(dir===1?' +':' −'):''}</button></th>`).join('')
  const body=result.map(r=>`<tr class="${r.some(c=>/Heuristic Learning|^Ours|LLM\+SR Zero-Tree/.test(c))?'ours':''}">${r.map(c=>'<td>'+esc(c??'—')+'</td>').join('')}</tr>`).join('')
  $('#matrix').innerHTML=`<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>${!result.length?'<p>'+T('没有匹配的行。','No matching rows.')+'</p>':''}`
  const note={
   tasks:T('逐任务名次以 109 个方法为分母。ROC AUC 越高越好，Log loss 和 RMSE 越低越好。','Ranks are among 109 entrants. Higher ROC AUC and lower log loss or RMSE are better.'),
   timing:T('14 项相同机器和批次的配对测试。首次耗时包括拟合。','Matched hosts and batches on 14 tasks. First use includes fitting.'),
   t20:T('T+E 表示调优集成版。差异为本文方法减去参照方法。','T+E denotes tuned ensembles. Differences use our score minus the reference.'),
   t32:T('统计成功回合数。','Values count successful episodes.'),
   t34:T('前五行报告终局成功率，RollBall 报告任意时刻成功率。','RollBall measures success at any step. Other rows use final success.'),
   t14:T('游戏行是平均回报，末两项汇总使用人类归一化得分。','Game rows use mean returns. HNS summarizes human-normalized scores.'),
   pools:T('各任务类型的候选方法数量不同。末四列为战胜对应方法的任务数。','Entrant counts vary by pool. Final columns count wins against each reference.')
  }
  $('#matrix-note').textContent=result.length+' / '+t.rows.length+' · '+($('#matrix').scrollWidth>$('#matrix').clientWidth?T('左右滑动查看更多列。','Scroll horizontally for more columns. '):'')+(note[key]||T('点击列名排序。缺失值表示未报告。','Select a column to sort. Missing values are unreported.'))
 }
 $('#matrix').onclick=e=>{let b=e.target.closest('[data-col]');if(!b)return
  dir=order===+b.dataset.col?-dir:1;order=+b.dataset.col;draw()}
 $('#sheet-choice').onchange=()=>{order=-1;$('#find-row').value='';$('#matrix').scrollLeft=0;$('#matrix').scrollTop=0;draw()}
 $('#find-row').oninput=()=>{draw();$('#matrix').scrollTop=0}
 $('#csv').onclick=()=>{
  let csv=[H[key].columns,...result].map(row=>row.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n')
  let link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));link.download='HL-'+key+'.csv'
  link.click();setTimeout(()=>URL.revokeObjectURL(link.href),18000)
 }
 draw()
}
document.addEventListener('change',e=>{
 if(e.target.id==='language-benchmark'){langTask=+e.target.value;studyUpdate(true);$('#language-benchmark').focus({preventScroll:true})}
})
document.addEventListener('click',e=>{
 const b=e.target.closest('button')
 if(!b)return
 const d=b.dataset
 if(d.sheet)dataDialog(d.sheet)
 if(d.jumpdemo){
  selectTask(d.jumpdemo)
  $('#demos').scrollIntoView()
 }
 for(let name of ['field','area','loss','textmetric'])if(d[name]){
  if(name==='field')field=d.field
  if(name==='area')area=d.area
  if(name==='loss')loss=d.loss
  if(name==='textmetric')textMetric=+d.textmetric
  studyUpdate(name!=='field')
  $('[data-'+name+'="'+d[name]+'"]')?.focus({preventScroll:true})
 }
})
