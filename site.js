'use strict';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)]
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const path={
speech:'M4 3h16a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H10l-6 4v-4H3V4zM8 13l3-7 3 7m-5-2h4m3-3h2m-2 4h1',
pad:'M7 5h10q3 0 4 5l1 7q0 4-4 1l-3-3H9l-3 3q-4 3-4-1l1-7q1-5 4-5ZM6 10h4M8 8v4m7-1h.2m2-2h.2',

robot:'M3 21h13M5 21v-4h9v4M7 17l-3-7m7 7-3-7m0-4 7-3 2 4-9 4M17 7l3 3m-4 5-1-3 5-2 2 4m-16-3a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z',
table:'M3 3h18v18H3zM3 9h18M3 15h18M9 3v18M15 9v12',
series:'M2 13h4l3-10 5 18 3-11 2 3h3',
pdf:'M6 2h8l5 5v15H5V2h1m8 0v6h5M9 13h6m-6 4h4',
copy:'M9 9h12v12H9zM5 15H3V3h12v2',
lang:'M2 5h12M8 2v3M4 8c1 4 4 6 7 8M12 5Q11 13 3 17M12 21l5-12 5 12m-8-4h6',
link:'M9 14l6-6m-5-1 3-3c5-5 12 2 7 7l-3 3m-3 2-3 3c-5 5-12-2-7-7l3-3',
quote:'M4 6h6v7l-4 5H4l3-6H4zM14 6h6v7l-4 5h-2l3-6h-3z',
expand:'M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6',close:'M5 5l14 14M5 19 19 5',
save:'M4 3h14l3 4v14H3V3zM8 3v5h8V3M8 21v-8h8v8',
folder:'M2 6h7l2 2h11v12H2zM2 6V4h8l2 2h8v2',code:'M7 7l-5 5 5 5m10-10 5 5-5 5m-3-14-4 18',
play:'M6 3l14 9-14 9Z',pause:'M7 4h3v16H7zM15 4h3v16h-3z',reset:'M4 6v5h5M4 11a8 8 0 1 1 2 7',
cam:'M3 6h5l2-3h4l2 3h5v14H3zM16 13a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z'
}
function ico(k){
 if(k==='git')return '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 .7a11.5 11.5 0 0 0-3.64 22.41c.57.1.78-.25.78-.55v-2.13c-3.2.69-3.88-1.36-3.88-1.36-.52-1.33-1.28-1.68-1.28-1.68-1.04-.72.08-.71.08-.71 1.16.08 1.76 1.19 1.76 1.19 1.03 1.75 2.7 1.25 3.36.95.1-.74.4-1.25.73-1.54-2.55-.29-5.23-1.27-5.23-5.68 0-1.26.45-2.29 1.19-3.09-.12-.29-.51-1.46.11-3.04 0 0 .97-.31 3.16 1.18a10.94 10.94 0 0 1 5.76 0c2.2-1.49 3.16-1.18 3.16-1.18.63 1.58.23 2.75.11 3.04.74.8 1.19 1.83 1.19 3.09 0 4.42-2.7 5.38-5.26 5.67.42.36.78 1.05.78 2.13v3.16c0 .3.21.66.79.55A11.5 11.5 0 0 0 12 .7Z"/></svg>'
 return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="${['play','pause'].includes(k)?'currentColor':'none'}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${path[k]}"/></svg>`
}
let en=new URLSearchParams(location.search).get('lang')==='en'
const T=(zh,eng)=>en?eng:zh, local=x=>typeof x==='string'?x:x[en?'en':'zh']
const repo='https://github.com/NJUAgent/Heuristic-Learning-Tabular'
const newtab='target="_blank" rel="noopener"'
const bib=`@misc{heuristiclearning,
  title = {Heuristic Learning},
  note = {Project website and interactive demonstrations},
  url = {https://njuagent.github.io/Heuristic-Learning-Tabular/}
}`
const EXTRA=window.HL_EXTRA||window.CSL_EXTRA||[]
let groups,current,model='v3',variant='fit',alt=false,anim=0,values={},toastTimer,idx=0
function menu(){
 groups=[
 {icon:'robot',title:T('机器人','Robotics'),items:{revo3:T('灵巧手旋球','In-hand rotation'),libero:T('LIBERO-PRO 修正项','LIBERO-PRO correction'),pendulum:T('倒立摆平衡','Pendulum balance'),arm:T('机械臂跟踪','Arm tracking')}},
 {icon:'table',title:T('表格数据','Tabular'),items:{fraud:T('金融 · 欺诈检测','Finance · Fraud'),clinic_wait:T('医疗 · 门诊等候','Healthcare · Wait time'),building_power:T('能源 · 建筑功率','Energy · Power')}},
 {icon:'speech',title:T('语言识别','Language ID'),items:{wili:'WiLI-2018',commonlid:'CommonLID',dsl:'DSL 2015 A'}},
 {icon:'series',title:T('时间序列','Time series'),items:{load:T('电力负荷预测','Load forecasting'),sensor:T('电机温度异常检测','Motor anomalies')}}
 ]
 for(const e of EXTRA){const g=groups.find(g=>g.icon===e.group);if(g)g.items[e.id]=local(e.title)}
}
const group=()=>groups.find(g=>Object.hasOwn(g.items,current))
const data=()=>DEMOS[current]
const is=id=>current===id
const extra=()=>EXTRA.find(e=>is(e.id))
const formula=()=>Object.hasOwn(window.FORMULAS,current)
function formulaDescription(){
 const src=T('附录公式','Appendix term'),ref=T('论文附录','Appendix')
 const info={
 libero:[T('关节跟踪误差修正','Correcting joint tracking error'),
 T('调整缩放后的位置误差与关节速度，观察 LIBERO-PRO 如何微调插值目标。修正角度最大为 0.0025 弧度。','Vary the scaled tracking error and joint speed to adjust the interpolated LIBERO-PRO target. The correction is capped at 0.0025 radians.'),
 [[ref,'C.2'],[T('增益','Gain'),'0.25'],[T('步长','Step'),'8 ms']],
 'Δu = 0.25 clip(0.008 f(g, v), −0.010, 0.010)'],
 wili:[T('词项的文档频率权重','Document-frequency weighting'),
 T('保持总词频不变，增加包含该词的文档数。把出现次数分散到更多文档，特征权重就会增大。','Keep the total count fixed and increase the number of documents containing a term. Dispersing the occurrences across documents increases its weight.'),
 [[ref,'D'],[T('词项','Features'),'4-gram'],[T('搜索种子','Seed'),'17']],
 'v = stable × log(1 + prop / (0.35 + 0.007 × other))'],
 commonlid:[T('文本长度与分数修正','Length-dependent correction'),
 T('观察字符匹配分 I 和长度分组的对数比 u 如何影响分数。固定 I 时，修正量的绝对值在 u 为零时最大。','Vary the character match I and the log ratio u for the length bin. For fixed I, the absolute correction peaks at u = 0.'),
 [[ref,'D'],[T('偏移量','Offset'),'0.1'],[T('搜索种子','Seed'),'41']],
 'ΔS = 0.012 tanh((0.773724 − I) / (0.1 + |u|))'],
 dsl:[T('词和相邻词对的交互','Token and bigram interaction'),
 T('C 汇总单词和词对的匹配程度，B 只衡量词对。符号回归保留了组合结构，并将系数拟合为 1.654265。','C combines token and bigram matches. B uses only bigrams. Symbolic regression retains the proposed interaction and fits a coefficient of 1.654265.'),
 [[ref,'D'],[T('拟合系数','Coefficient'),'1.654265'],[T('搜索种子','Seed'),'17']],
 'score = 1.654265 × C × (C + B)']
 }
 const [name,description,stats,eq]=info[current]
 return [name,src,description,current+'.py',stats,eq+T('。此脚本只重现附录中的计算项，输入为示例值，无法单独复现整套基准成绩。','. This script reproduces one term from the appendix on sample inputs. A complete benchmark run also needs the rest of the program and its data.')]
}
function config(){
 if(formula())return formulaDescription()
 let m=data()?.metrics
 if(extra()){
  let x=extra()
  return [local(x.title),local(x.source),local(x.description),x.file,x.metrics.map(([a,b])=>[local(a),local(b)]),local(x.note)]
 }
 switch(current){
 case 'revo3':return [T('灵巧手掌内旋球','Dexterous in-hand rotation'),'Revo3 · MuJoCo',
 T('21 个关节共享一组正弦和余弦信号。手指轮流推球、松开，让球在掌中持续转动。','A sine–cosine pair drives 21 joints. The fingers take turns pushing and releasing the ball to keep it rolling.'),
 variant==='fit'?'revo3.py':'minimal.py',
 [[T('关节自由度','Degrees of freedom'),'21'],[T('原控制器大小','Original controller'),'103 B'],[T('20 秒旋转圈数','Turns in 20 s'),'5.74']],
 T('视频为原策略的 10 秒 MuJoCo 仿真。20 秒转数和控制器大小来自 Revo3 项目说明。复拟合版本在 192 个候选式中重新识别出频率 8 rad/s，保留原关节编码。','This 10 s MuJoCo replay uses the original policy. The Revo3 README reports the 20 s rotation count and code size. Our refit recovered 8 rad/s from 192 candidates and reuses the joint encoding.')]
 case 'pendulum':return [T('扰动后的倒立摆平衡','Balancing after a disturbance'),T('教学仿真','Simulation'),
 T('在 2.20 秒和 4.65 秒给摆杆施加冲击。控制器根据角度和角速度调节力矩，让摆杆回到竖直位置。','Two impulses at 2.20 s and 4.65 s disturb the pendulum. Angle and velocity determine the torque needed to restore balance.'),'pendulum.py',
 [[T('最长恢复时间','Longest recovery'),m.recovery_s+' s'],[T('峰值力矩','Peak torque'),m.peak_torque_Nm+' N·m'],[T('扰动次数','Impulses'),m.kicks]],
 T('恢复时间指每次冲击后回到 ±2° 并保持到下一次冲击或实验结束的用时。指标按 120 Hz 计算，动画按 30 Hz 回放。','Recovery ends when the angle stays within ±2° for the rest of that interval. The simulation uses 120 Hz and playback uses 30 Hz.')]
 case 'arm':return [T('单关节机械臂轨迹跟踪','Single-link arm tracking'),T('教学仿真','Simulation'),
 T('让机械臂末端跟随橙色目标。控制器用位置误差、速度误差和重力补偿计算每一步的关节力矩。','The arm follows the orange target. The policy combines position and speed errors with gravity compensation to set joint torque.'),'arm.py',
 [['RMSE',m.rmse_deg+'°'],['MAE',m.mae_deg+'°'],[T('峰值力矩','Peak torque'),m.peak_torque_Nm+' N·m']],
 T('角度从水平向右起算，逆时针为正。误差由 8 秒单次仿真的 961 个采样点计算。','Angles increase counterclockwise from the horizontal. Metrics use 961 samples from one eight-second trial.')]
 case 'fraud':return [T('交易欺诈概率预测','Transaction fraud prediction'),T('论文代码','Paper code'),
 T('调整一笔合成交易的风险分数、交易频度和 CVV 重试次数，比较两种程序输出的欺诈概率。','Change a synthetic transaction’s risk, velocity and CVV retries to compare fraud scores from two programs.'),
 model==='v3'?'symbolic_full.py':'minimal_golf.py',
 [['ROC AUC',model==='v3'?'0.941474':'0.937766'],['Log loss',model==='v3'?'0.046843':'0.048351'],[T('留出样本','Holdout rows'),'139,992']],
 T('指标摘自论文表 2。交互预测来自仓库脚本对 10,404 组合成输入的离线计算，未使用真实交易。PySR-V3 源码注释报告 AUC 0.941323，与论文数值有差异。','Metrics follow manuscript Table 2. The repository scripts scored 10,404 synthetic inputs offline. The PySR-V3 source comment gives a different AUC of 0.941323.')]
 case 'clinic_wait':case 'building_power':{
 const clinic=is('clinic_wait'),unit=data()[en?'unit_en':'unit_zh']
 return [clinic?T('门诊挂号等候时间','Outpatient registration wait'):T('建筑用电功率估计','Building power demand'),T('合成数据','Synthetic data'),
 clinic?T('调整排队人数、窗口数和办理时长，观察增加一个窗口能节省多少等候时间。','Change queue length, open desks and service time to see how opening another desk affects the wait.'):T('模型根据室外温度、在楼人数与建筑面积估算用电功率。尝试改变温度，观察制冷和供暖需求。','Adjust temperature, occupancy and floor area to explore how heating and cooling affect power demand.'),
 current+'.py',[['MAE',m.mae.toFixed(2)+' '+unit],['RMSE',m.rmse.toFixed(2)+' '+unit],['R²',m.r2.toFixed(4)]],
 T('使用 768 条合成样本拟合、256 条筛选、160 条独立测试。','The synthetic split uses 768 training, 256 validation and 160 test rows. ')+(clinic?T('仅用于演示挂号流程，不涉及患者资料或临床判断。','This operations example uses no patient records or clinical assessments.'):T('测试指标只描述此模拟场景。','Metrics apply only to this simulated scenario.'))]}
 case 'load':return [T('逐小时电力负荷预测','Hourly electricity demand'),T('合成数据','Synthetic data'),
 T('用日历和气温预报预测下一小时的负荷。沿曲线移动，查看连续 72 次预测与观测值的偏差。','Calendar and weather inputs predict demand one hour ahead. Inspect 72 successive forecasts against observed values.'),'load.py',
 [['MAE',m.MAE.toFixed(2)+' MW'],['RMSE',m.RMSE.toFixed(2)+' MW'],['MAPE',m.MAPE.toFixed(2)+'%']],
 T('按时间顺序用 84 天拟合、14 天选式、3 天测试。直接沿用前一天同一时刻负荷的基线 MAE 为 4.10 MW。','Chronological split of 84 training days, 14 validation days and 3 test days. A 24 h lag baseline has an MAE of 4.10 MW.')]
 case 'sensor':return [T('电机温度异常检测','Motor temperature anomalies'),T('合成数据','Synthetic data'),
 T('用电机转速、风扇占空比和环境温度估计正常温度。实测与估计的差值超过阈值时，对应点位会高亮。','Motor speed, fan duty and ambient temperature estimate normal operation. Highlighted samples exceed the residual threshold.'),'sensor.py',
 [[T('命中点数','True positives'),m.true_positives+' / 10'],[T('误报点数','False positives'),m.false_positives],['F1',m.F1.toFixed(2)]],
 T('在 120 分钟的合成序列中注入 4 段共 10 个异常点。阈值取验证集绝对残差的第 99.5 百分位，约为 1.391 °C。','Four intervals contain ten altered samples in 120 minutes. The cutoff of 1.391 °C is the 99.5th percentile of absolute validation residuals.')]
 }
}

function btn(icon,title,action,show=false){
 return `<button data-act="${action}" title="${title}" aria-label="${title}">${ico(icon)}${show?'<span>'+title+'</span>':''}</button>`
}
function tabs(arr,key,attr){
 return arr.map(([id,name])=>`<button ${attr}="${id}" aria-pressed="${key===id}">${name}</button>`).join('')
}
function header(){
 document.documentElement.lang=en?'en':'zh-CN'
 $('#language').innerHTML=ico('lang')+T('EN','中文')
 $('#nav').innerHTML=`<a href="#results">${T('论文实验','Experiments')}</a><a href="#demos">${T('互动演示','Demos')}</a><a href="#method">${T('研究方法','Method')}</a>`
 $('#actions').innerHTML=`<a class="primary" href="#demos">${ico('play')}${T('体验演示','Try demos')}</a><a href="${repo}" ${newtab}>${ico('git')}GitHub</a>${btn('quote',T('引用','Cite'),'bib',true)}`
 $('#share').innerHTML=ico('link')+'<span>'+T('复制演示链接','Copy demo link')+'</span>'
 $('#share').title=T('复制演示链接','Copy demo link')
 $('#category').setAttribute('aria-label',T('任务类型','Domain'))
 $('#tasks').setAttribute('aria-label',T('选择任务','Select a task'))
}
function navigate(){
 const g=group()
 $('#category').innerHTML=tabs(groups.map(a=>[a.icon,ico(a.icon)+a.title]),g.icon,'data-group')
 $('#tasks').innerHTML=tabs(Object.entries(g.items),current,'data-task')
}
function syntax(source){
 const patt=/("""[\s\S]*?"""|#[^\n]*|b?'[^'\n]*'|b?"[^"\n]*"|\b(?:None|if|else|def|class|return|in|for|as|and|or|import|from|with|is|True|False|not|while)\b|\b(?:sin|cos|range|abs|max|min|predict|policy|print|simulate|predict_fraud_proba|array|tanh|exp|clip|log1p|maximum)\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/g
 let index=0,out=''
 for(const m of source.matchAll(patt)){
  out+=esc(source.slice(index,m.index))
  const x=m[0],cls=x[0]==='#'||x.startsWith('"""')?'comment':/^[b]?["']/.test(x)?'str':/^\d/.test(x)?'num':source[m.index+x.length]==='('?'fn':'kw'
  out+='<span class="'+cls+'">'+esc(x)+'</span>'
  index=m.index+x.length
 }
 return out+esc(source.slice(index))
}
function snippet(file){
 let s=extra()?.code||SOURCES[file]||''
 let lines=s.trimEnd().split('\n'),i=lines.findIndex(line=>/^def (policy|predict|predict_fraud_proba)\(/.test(line))
 if(i<0)i=0
 return [s,lines.slice(i,i+9).join('\n'),i]
}
const closeBtn=()=>btn('close',T('关闭','Close'),'close')
function codebar(file,modal=false){
 return `<div class="codebar">${ico('code')}<b>${esc(file)}</b><div class="toolset">${btn('copy',T('复制源码','Copy code'),'copy')}${modal?'':btn('expand',T('查看完整源码','View full source'),'full')}${btn('save',T('下载 .py','Save .py'),'save',true)}${modal?closeBtn():''}</div></div>`
}
function details(){
 const [title,source,desc,file,stats,note]=config()
 const [text,short]=snippet(file)
 const metric=stats.map(([k,v])=>`<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('')
 $('#details').innerHTML=`<div class="title"><h2>${esc(title)}</h2><small>${esc(source)}</small></div><p>${esc(desc)}</p><dl>${metric}</dl>
 <div class="codebox">${codebar(file)}<pre tabindex="0" aria-label="Python"><code>${syntax(short)}</code></pre><button class="more" data-act="full">${T('查看完整代码','View full code')} · ${text.trimEnd().split('\n').length} ${T('行','lines')}</button></div>`
 const [url,pack]=formula()?['programs/formulas.zip',T('附录公式合集','Appendix formulas')]:extra()?[extra().zip,T('复现包','Files')]:is('revo3')?['media/revo3.zip',T('模型与仿真包','Simulation kit')]:is('fraud')?['programs/fraud.zip',T('脚本与示例数据','Scripts and inputs')]:['programs/reproduce.zip',T('复现符号搜索','Reproduce search')]
 $('#support').innerHTML=`<div class="under"><div class="source">${is('revo3')?tabs([['fit','LLM + SR '+T('复拟合','refit')],['orig',T('原控制器','Original policy')]],variant,'data-variant'):is('fraud')?`<a href="${repo}" ${newtab}>${ico('git')}${T('论文仓库','Repository')}</a>`:formula()?T('依据论文公式编写','Implemented from the paper'):esc(extra()?local(extra().source):T('LLM + SR · 教学示例','LLM + SR · Teaching example'))}</div>
 ${url?`<a class="package" href="${esc(url)}" download>${ico('folder')}${pack} (.zip)</a>`:''}</div><p>${esc(note)}${is('fraud')?' <button data-act="fixed">'+T('查看固定特征','View fixed features')+'</button>':''}</p>`
}
function openDialog(bar,inside,style=''){
 const d=$('#modal')
 d.className=style
 $('.modalbar').innerHTML=bar
 $('.modalbody').innerHTML=inside
 d.showModal()
 $('.modalbody').scrollTop=0
}
function notice(message){
 clearTimeout(toastTimer);$('#toast').textContent=message;$('#toast').classList.add('show')
 toastTimer=setTimeout(()=>$('#toast').classList.remove('show'),2300)
}
async function copy(s){
 try{await navigator.clipboard.writeText(s)}
 catch{
  let t=document.createElement('textarea');t.value=s;t.style.position='fixed';t.style.top='0'
  ($('#modal').open?$('#modal'):document.body).appendChild(t);t.select()
  const ok=document.execCommand('copy');t.remove()
  if(!ok)return window.prompt(T('请复制以下内容','Copy this text'),s)
 }
 notice(T('已复制到剪贴板','Copied to clipboard'))
}
function action(act){
 let file=config()[3],src=snippet(file)[0]
 if(act==='full')openDialog(codebar(file,true),'<pre><code>'+syntax(src)+'</code></pre>','dark')
 if(act==='close')$('#modal').close()
 if(act==='copy')copy(src)
 if(act==='save'){
  let a=document.createElement('a')
  a.download=file;a.href=URL.createObjectURL(new Blob([src],{type:'text/plain;charset=utf-8'}))
  document.body.appendChild(a);a.click();a.remove()
  setTimeout(()=>URL.revokeObjectURL(a.href),20000)
 }
 if(act==='bib')openDialog('<b>BibTeX</b>'+btn('copy',T('复制','Copy'),'bibcopy',true)+closeBtn(),'<pre>'+esc(bib)+'</pre><p>'+T('此条目用于引用项目网站与演示。','This entry cites the project page and its demonstrations.')+'</p>')
 if(act==='bibcopy')copy(bib)
 if(act==='fixed')openDialog('<b>'+T('固定输入','Fixed inputs')+'</b>'+closeBtn(),'<pre>'+esc(JSON.stringify(data().fixed,null,2))+'</pre>')
 if(act.startsWith('figure')){
  const n=act.slice(-1)
  openDialog('<b>'+T('方法示意图','Method illustration')+'</b><a href="media/Figure-'+n+'.pdf" '+newtab+'>PDF</a>'+closeBtn(),'<img alt="" src="media/Figure-'+n+'-preview.png?v=hl-01">','paper')
 }
 if(act==='expand'){
  const box=$('#media')
  if(document.fullscreenElement)document.exitFullscreen()
  else if(box.requestFullscreen)box.requestFullscreen().catch(()=>box.classList.toggle('wide'))
  else if($('video')?.webkitEnterFullscreen)$('video').webkitEnterFullscreen()
  else box.classList.toggle('wide')
 }
}
function sections(){
 researchHeader()
 $('#methods').innerHTML=`<h2>${T('研究方法','Method')}</h2>
 <p>${T('学习从一段能运行的程序开始。大语言模型分析残差或失败轨迹，调整输入表示和决策规则。需要数学表达式时，符号回归搜索候选项并拟合常数。只有整段程序通过验证、数值检查和成本限制后，修改才会保留。','Learning starts with a working program. A language model examines residuals or failed episodes and revises representations or decision rules. Where a formula is useful, symbolic regression searches expressions and fits constants. Each revised program must pass validation, numerical checks and cost limits.')}</p>
 <div class="figs">${[T('固定结构与程序改写','Fixed structure and program revision'),T('从误差诊断到可执行程序','From error analysis to executable code')].map((s,i)=>`<figure><button data-act="figure${i+1}" aria-label="${s}"><img loading="lazy" alt="${s}" src="media/Figure-${i+1}-preview.png?v=hl-01">${ico('expand')}</button><figcaption>${s}</figcaption></figure>`).join('')}</div>
 <p class="note">${T('两张图以合成数据展示数学程序的搜索过程。实际部署可以保留统计量、查找表或拟合模型。例如，Amazon Employee Access 结合组内审批记录和树模型得分，时间序列任务则允许树模型并省略内层符号搜索。','Both illustrations use a synthetic example. Deployed programs can also retain statistics, lookup tables or fitted models. Amazon Employee Access combines approval histories with tree scores. The forecasting study allows trees and omits the inner symbolic search.')}</p>`
 $('#footer').innerHTML=`<a href="#top" class="logo"><img src="mark.svg" width="29" height="29" alt="">Heuristic Learning</a><div><a href="programs/LICENSE-revo3.txt" ${newtab}>Revo3 · MIT</a><a href="programs/LICENSE-tabular.txt" ${newtab}>Tabular · MIT</a><a href="${repo}" ${newtab}>GitHub</a></div>`
}

const media=$('#media')
function resetValues(){
 values={}
 for(let input of data()?.inputs||[])values[input.key]=input.default
}
function chartInput(label,max,x){
 return `<input aria-label="${label}" type="range" id="timeline" min="0" max="${max}" step="1" value="${x}">`
}
function video(){

 const src=alt?'revo3-alt':'revo3'
 media.innerHTML=`<video aria-label="Revo3 · MuJoCo" muted loop playsinline preload="metadata" poster="media/${src}.jpg" src="media/${src}.mp4"></video>
 <div class="angles">${ico('cam')}${tabs([['front',T('侧视','Side')],['top',T('俯视','Top')]],alt?'top':'front','data-camera')}</div>
 <div class="transport"><button id="toggle"></button><time></time>${chartInput(T('视频进度','Video position'),1000,0)}${btn('expand',T('全屏','Full screen'),'expand')}</div>`
 const v=$('video'),toggle=$('#toggle'),slider=$('#timeline')
 let playing= !matchMedia('(prefers-reduced-motion: reduce)').matches
 const draw=()=>{
  toggle.innerHTML=ico(v.paused?'play':'pause')
  toggle.setAttribute('aria-label',v.paused?T('播放','Play'):T('暂停','Pause'))
  slider.value=Math.round(v.currentTime*100)
  $('time').textContent='0:'+String(Math.floor(v.currentTime)).padStart(2,'0')+' / 0:10'
 }
 function run(){v.play().catch(()=>{if(v.isConnected)draw()})}
 toggle.onclick=v.onclick=()=>{playing=v.paused;playing?run():v.pause()}
 v.ontimeupdate=v.onplay=v.onpause=()=>{if(v.isConnected)draw()}
 slider.oninput=()=>{if(v.readyState)v.currentTime=Number(slider.value)/100}
 $$('[data-camera]').forEach(b=>b.onclick=()=>{
  const next=b.dataset.camera==='top'
  if(alt===next)return
  alt=next;const pos=v.currentTime,filename=alt?'revo3-alt':'revo3'
  $$('[data-camera]').forEach(x=>x.setAttribute('aria-pressed',x===b))
  v.poster='media/'+filename+'.jpg'
  v.onloadedmetadata=()=>{v.currentTime=pos;if(playing)run()}
  v.src='media/'+filename+'.mp4';v.load()
 })
 draw()
 if(playing)run()
}
function curve(a,x,y){
 return a.map((v,i)=>(i?'L':'M')+x(i).toFixed(2)+' '+y(v).toFixed(2)).join(' ')
}
const svg=(size,content)=>`<svg viewBox="0 0 ${size}" xmlns="http://www.w3.org/2000/svg" class="plot" aria-hidden="true">${content}</svg>`
const rule=(x,y,u,v,c='#d9deed',extra='')=>`<line x1="${x}" x2="${u}" y1="${y}" y2="${v}" stroke="${c}" ${extra}/>`
const point=(x,y,c,r=5)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="#fff" stroke-width="2"/>`
const label=(x,y,t,anchor='start')=>`<text x="${x}" y="${y}" text-anchor="${anchor}" fill="#51617e" font-size="16">${t}</text>`
const blue='#763877',green='#008478',orange='#dc522c'
function motion(){
 const pend=is('pendulum'),d=data(),a=d.trajectory,n=a.t.length-1
 const x=i=>40+510*i/n, y=v=>73-v*(pend?1.54:1.07)
 const pivotX=pend?274:172,pivotY=pend?175:120
 const segment=(deg,length=134)=>{let angle=(pend?deg-90:-deg)*Math.PI/180;return [pivotX+length*Math.cos(angle),pivotY+length*Math.sin(angle)]}
 const stage=`<defs><pattern id="grid" width="23" height="23" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.3" fill="#d6ddee"/></pattern></defs><rect width="570" height="234" fill="url(#grid)"/>
 <path d="M${segment(pend?-52:51).join(' ')} A134 134 0 0 1 ${segment(pend?52:-51).join(' ')}" fill="none" stroke="#b6bfd4" stroke-width="2" stroke-dasharray="5 6"/>
 <g id="stick"></g>`
 const trace=[0,1,2,3,4].map(i=>rule(x(i*n/4),16,x(i*n/4),127)+label(x(i*n/4),149,i*2+'s','middle')).join('')
 +rule(x(0),y(0),x(n),y(0))+label(11,y(0)+6,'0°')
 +d.events.map(e=>rule(x(e.t*30),12,x(e.t*30),129,orange,'stroke-dasharray="3 4"')).join('')
 +`<path fill="none" stroke="${blue}" stroke-width="3" d="${curve(a.angle,x,y)}"/><path fill="none" stroke="${orange}" stroke-dasharray="6 5" stroke-width="2.5" d="${curve(a.target,x,y)}"/><g id="cursor"></g>`
 media.innerHTML=`<div class="motion"><div class="scene">${svg('570 234',stage)}<div id="live"></div></div>
 <div class="legend"><span>${T('实际角度','Actual angle')}</span><span class="orange">${T('目标角度','Target angle')}</span></div>
 ${svg('570 158',trace)}<div class="transport"><button id="toggle"></button><time></time>${chartInput(T('仿真时间','Simulation time'),n,0)}${btn('expand',T('全屏','Full screen'),'expand')}</div></div>`
 let playing=!matchMedia('(prefers-reduced-motion: reduce)').matches,pos=0,last=performance.now()
 const toggle=$('#toggle'),slider=$('#timeline')
 function draw(){
  const i=Math.min(n,Math.round(pos)),v=a.angle[i],to=a.target[i]
  let [tx,ty]=segment(to),[ax,ay]=segment(v)
  $('#stick').innerHTML=rule(pivotX,pivotY,tx,ty,orange,'stroke-dasharray="5 4" stroke-width="3"')+
    rule(pivotX,pivotY,ax,ay,'#282e68','stroke-linecap="round" stroke-width="20"')+
    rule(pivotX,pivotY,ax,ay,blue,'stroke-linecap="round" stroke-width="14"')+
    point(pivotX,pivotY,'#192342',16)+point(pivotX,pivotY,'#c0c5dd',5)+point(ax,ay,blue,13)+point(tx,ty,orange,6)
  $('#live').innerHTML=v.toFixed(1)+'°<br>'+a.torque[i].toFixed(2)+' N·m'
  $('#cursor').innerHTML=rule(x(i),12,x(i),127,blue)+point(x(i),y(v),blue,6)
  slider.value=i
  $('time').textContent=a.t[i].toFixed(2)+' / 8 s'
 }
 function step(now){
  if(!playing)return
  pos=(pos+Math.min(100,now-last)*.03)%(n+.01);last=now
  draw();anim=requestAnimationFrame(step)
 }
 function sync(){
  cancelAnimationFrame(anim)
  toggle.setAttribute('aria-label',playing?T('暂停','Pause'):T('播放','Play'))
  toggle.innerHTML=ico(playing?'pause':'play')
  last=performance.now();draw();if(playing)anim=requestAnimationFrame(step)
 }
 toggle.onclick=()=>{playing=!playing;sync()}
 slider.oninput=()=>{playing=false;pos=+slider.value;sync()}
 sync()
}
function score(vals){
 const {g,v,C,B,I,u,n,tf,prop,other}=vals
 if(is('libero'))return .25*Math.max(-.01,Math.min(.01,.008*(-.00495+1.07148*Math.tanh(g-v)+.01425*g*Math.abs(g))))
 if(is('commonlid'))return .012*Math.tanh((.773724-I)/(.1+Math.abs(u)))
 if(is('dsl'))return 1.654265*C*(C+B)
 if(is('wili'))return (n/(n+1.3))**.55*(n/tf)**.25*Math.log1p(prop/(.35+.007*other))
 if(is('fraud'))return data()[model][((vals.merchant_risk_score/2)*51+vals.velocity_score)*4+vals.cvv_retry_count]*100
 const {queue,desks,service,temperature,occupancy,area}=vals
 if(is('clinic_wait'))return 5.04150989+.398179723*service+.922513268*queue*service/Math.max(1,desks)+.294292815*Math.max(0,queue-21)
 return 9.11742219+.0700590518*occupancy+.0190306743*area+.00170333129*area*Math.max(0,12-temperature)+.00283122613*area*Math.max(0,temperature-23)
}
function tabular(){
 const d=data(),fraud=is('fraud'),unit=fraud?'%':local({zh:d.unit_zh,en:d.unit_en})
 const title=formula()?({libero:T('关节修正量 Δu','Joint correction Δu'),dsl:T('交互项得分','Interaction score'),commonlid:T('分数修正量 ΔS','Correction ΔS'),wili:T('特征权重 v','Feature weight v')})[current]:fraud?T('预测欺诈概率','Fraud probability'):is('clinic_wait')?T('预计等候时长','Estimated wait'):T('预计功率','Power estimate')
 const inputs=d.inputs
 const options=fraud?tabs([['v3','PySR-V3'],['golf','Minimal Golf']],model,'data-model'):'<span>'+T('模拟输入','Synthetic inputs')+'</span>'
 media.innerHTML=`<div class="calculator"><div class="modelBar">${options}${btn('reset',T('重置','Reset'),'reset',true)}</div>
 <div class="readout"><div>${title}<output id="value"></output></div><div class="sweep"></div></div>
 <div class="controls">${inputs.map(q=>`<label>${local(q)}<b id="val-${q.key}"></b><input type="range" min="${q.min}" max="${q.max}" step="${q.step}" value="${values[q.key]}" data-param="${q.key}"></label>`).join('')}</div></div>`
 let active=inputs[0]
 function update(){
  for(let q of inputs)$('#val-'+q.key).textContent=values[q.key]+' '+q[en?'unit_en':'unit_zh']
  const prediction=score(values)
  $('#value').innerHTML=prediction.toFixed(formula()?6:2)+' <small>'+unit+'</small>'
  const a=active, series=[]
  for(let i=0;i<=Math.round((a.max-a.min)/a.step);i++)series.push(score({...values,[a.key]:a.min+i*a.step}))
  const lo=Math.min(...series),hi=Math.max(...series),x=i=>10+i/(series.length-1)*199,y=v=>77-65*(v-lo)/(hi-lo||1)
  const line=curve(series,x,y)
  $('.sweep').innerHTML=svg('220 90',`<path d="${line} L209 86H10Z" fill="#efe2f3"/><path d="${line}" fill="none" stroke="${blue}" stroke-width="3"/>${point(x((values[a.key]-a.min)/a.step),y(prediction),orange,6)}`)+'<div>'+local(a)+' · '+a.min+'–'+a.max+'</div>'
 }
 $$('[data-param]').forEach((el,i)=>{el.oninput=()=>{active=inputs[i];values[active.key]=Number(el.value);update()}})
 $('[data-act="reset"]').onclick=()=>{resetValues();tabular()}
 update()
}
function timeseries(){
 const d=data(), a=d.actual,b=d.predicted,n=a.length-1,sensor=is('sensor')
 const unit=d.unit,time=sensor?'min':'h'
 const lo=Math.floor(Math.min(...a,...b))-1,hi=Math.ceil(Math.max(...a,...b))+1
 const x=i=>50+483*i/n,y=v=>250-222*(v-lo)/(hi-lo)
 let inner=''
 for(let i=0;i<=4;i++){
  const v=lo+i*(hi-lo)/4
  inner+=rule(50,y(v),533,y(v))+label(42,y(v)+5,v.toFixed(1),'end')
  const t=Math.round(i*n/4);inner+=label(x(t),276,t+' '+time,'middle')
 }
 inner+=`<path d="${curve(a,x,y)}" stroke="${blue}" stroke-width="3" fill="none"/><path d="${curve(b,x,y)}" stroke="${green}" stroke-width="2.6" stroke-dasharray="6 4" fill="none"/>`
 inner+=d.detected.map(i=>point(x(i),y(a[i]),orange,5)).join('')+'<g id="cursor"></g>'
 media.innerHTML=`<div class="times"><div class="legend"><span>${T('观测','Observed')}</span><span class="green">${T('模型','Predicted')}</span>${sensor?'<span class="orange">'+T('异常','Flagged')+'</span>':''}</div>
 <div id="readings"></div><div class="canvas">${svg('570 290',inner)}</div>${chartInput(T('选择时间点','Select time'),n,idx)}</div>`
 const slider=$('#timeline')
 function update(i){
  idx=Math.min(n,Math.max(0,i));slider.value=idx
  $('#cursor').innerHTML=rule(x(idx),14,x(idx),250,'#535d84','stroke-dasharray="3 4"')+point(x(idx),y(b[idx]),green,6)+point(x(idx),y(a[idx]),d.detected.includes(idx)?orange:blue,6)
  $('#readings').innerHTML=`<span>${idx} ${time}</span><b>${a[idx].toFixed(2)} ${unit}</b><b>${b[idx].toFixed(2)} ${unit}</b><span class="${d.detected.includes(idx)?'alert':''}">Δ ${(a[idx]-b[idx]).toFixed(2)}</span>`
 }
 slider.oninput=()=>update(+slider.value)
 const graph=$('.canvas svg')
 graph.onpointerdown=graph.onpointermove=e=>{const box=graph.getBoundingClientRect();update(Math.round(((e.clientX-box.left)*570/box.width-50)*n/483))}
 update(idx)
}

function render(){
 cancelAnimationFrame(anim)
 if($('video'))$('video').pause()
 media.className=group().icon+(is('revo3')?' revo':formula()?' calc-term':'')
 navigate();details()
 let e=extra()
 if(e){
  media.innerHTML=e.video?`<video controls playsinline src="${esc(e.video)}"></video>`:`<img src="${esc(e.image)}" alt="${esc(local(e.title))}">`
 }else if(formula())tabular()
 else if(is('revo3'))video()
 else if(group().icon==='robot')motion()
 else if(group().icon==='table')tabular()
 else timeseries()
}
function selected(){
 let u=new URL(location.href)
 if(location.protocol!=='file:')u.searchParams.set('lang',en?'en':'zh')
 u.hash='demo/'+current+(is('fraud')?'/'+model:is('revo3')?'/'+variant:'')
 return u.href
}
function selectTask(id,save=true){
 current=id
 if(!group())current='revo3'
 idx=is('sensor')?15:23
 resetValues()
 if(save)history.pushState({},'',selected())
 render()
}
function restore(){
 let [a,k,f]=location.hash.slice(1).split('/')
 en=new URLSearchParams(location.search).get('lang')==='en'
 studyRoute();menu();header();sections()
 model=f==='golf'?'golf':'v3';variant=f==='orig'?'orig':'fit'
 selectTask(a==='demo'?k:'revo3',false)
}
$('#language').onclick=()=>{
 en=!en
 const u=new URL(location.href);if(location.protocol!=='file:')u.searchParams.set('lang',en?'en':'zh');history.replaceState({},'',u.href)
 menu();header();sections();render()
}
$('#share').onclick=()=>copy(selected())
document.addEventListener('click',e=>{
 let b=e.target.closest('button')
 if(!b)return
 const q=b.dataset
 if(q.act)action(q.act)
 if(q.act==='copy'||q.act==='bibcopy'){
  const old=b.innerHTML
  b.classList.add('copied')
  b.innerHTML='✓'
  setTimeout(()=>{b.innerHTML=old;b.classList.remove('copied')},1400)
 }
 if(q.group&&q.group!==group().icon)selectTask(Object.keys(groups.find(g=>g.icon===q.group).items)[0])
 if(q.task&&!is(q.task))selectTask(q.task)
 if(q.variant){variant=q.variant;history.replaceState({},'',selected());details()}
 if(q.model){model=q.model;history.replaceState({},'',selected());details();tabular()}
 if(q.jump){model=q.jump;selectTask('fraud');$('#demos').scrollIntoView()}
})
$('#modal').onclick=e=>{if(e.target.id==='modal'){
 const r=e.target.getBoundingClientRect()
 if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close()
}}
document.addEventListener('keydown',e=>{if(e.key==='Escape')media.classList.remove('wide')})
window.addEventListener('popstate',()=>{
 if(location.hash.startsWith('#results/')){studyRoute();showResults()}
 else if(location.hash.startsWith('#demo/')||!location.hash)restore()
})
restore()
if(location.hash.startsWith('#demo/'))requestAnimationFrame(()=>$('#demos').scrollIntoView({behavior:'instant'}))
if(location.hash.startsWith('#results/'))requestAnimationFrame(()=>$('#results').scrollIntoView({behavior:'instant'}))
