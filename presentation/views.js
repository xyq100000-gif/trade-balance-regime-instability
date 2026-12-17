const state={page:'deadline',day:28,model:'sarima',target:'2025-01',omit:2025,h:'all',outcome:'evaluation',rule:'errors36',edition:'first'};
const brand=()=>T('US trade forecasts','美国贸易差额预测');
const subtitle=()=>T('Monthly archive   /   2002 – 2026','月度发布档案   /   2002 – 2026');
const tabs=()=>[['deadline',T('The deadline','截止日')],['dispatch',T('Earlier delivery','提前交付')],['models',T('Model choice','模型选择')],['bands',T('Uncertainty','区间评估')],['vintage',T('The 2025 path','2025 年回放')]];
const footer=()=>T('US Census Bureau and BEA · Retrospective replay through 8 Dec 2026 · USD billions, seasonally adjusted','美国人口普查局与经济分析局 · 历史回放截至 2026 年 12 月 8 日 · 单位为十亿美元，已季调');
const models=()=>({sarima:'SARIMA',median6:T('6-month median','6 个月中位数'),mean3:T('3-month mean','3 个月均值'),mean12:T('12-month mean','12 个月均值'),blend:T('50/50 blend','等权组合'),last:T('Last value','最近值'),seasonal:T('Prior year','去年同期')});
const rules=()=>({gaussian:T('Gaussian','高斯区间'),errors36:T('36 errors','36 期误差'),errors60:T('60 errors','60 期误差'),scaled60:T('Scaled 60','60 期标准化'),signed39:T('Signed 39','39 期有符号')});
const editions=()=>({first:T('First publication','首次公布'),ft900_2602:T('Feb 2026','2026 年 2 月'),ft900_2606:T('Jun 2026','2026 年 6 月'),ft900_2610:T('Oct 2026','2026 年 10 月')});
const targets=()=>({evaluation:T('First · 94 months','初值 · 94 个月'),matched_first:T('First · paired 82','初值 · 配对 82 个月'),matched_plus12:T('12 issues later · paired 82','12 期后 · 配对 82 个月')});
const policy=()=>[options('day',T('Calendar days after month end','月末后天数'),[25,28,30].map(d=>[d,'+'+d])),options('model',T('History-only model','仅用历史数据的模型'),['sarima','median6'].map(v=>[v,models()[v]]))];
const horizon=()=>options('h',T('Forecast steps','预测步长'),[['all',T('Pooled','合并')],...['1','3','6','12'].map(v=>[v,v])]);
const samples=()=>options('outcome',T('Scoring target','评分目标'),Object.entries(targets()));
const match=r=>r.day===state.day&&r.model===state.model;
const scoreSubset=r=>r.sample===state.outcome&&String(r.horizon)===state.h;
const units=()=>T('USD billions','十亿美元');
const clean=rows=>rows.map(r=>Object.fromEntries(Object.entries(r).map(([k,v])=>[k,v??''])));
function shares(r){
 const pieces=[[r.lower_abs_error,T('better','改善'),'var(--accent)'],[r.higher_abs_error,T('worse','变差'),'var(--alt)'],[r.n-r.lower_abs_error-r.higher_abs_error,T('unchanged','不变'),'#94a7ba']];
 return '<div class="slices" aria-hidden="true">'+pieces.map(([n,l,c])=>'<div style="width:'+pct(n/r.n,5)+';background:'+c+'"></div>').join('')+'</div><div class="barlabels">'+pieces.map(([n,l,c])=>'<span><i style="background:'+c+'"></i><b>'+n+'</b>'+l+'</span>').join('')+'</div>';
}
const tick=(title,amount,desc,cls='')=>'<div class="tick '+cls+'"><b>'+title+'</b><strong>'+amount+'</strong><span>'+desc+'</span></div>';
function deadline(){
 const scores=D.deadline_scores.filter(r=>r.model===state.model),s=scores.find(match),rows=D.deadlines.filter(match);
 const r=rows.find(x=>x.target===state.target),e=D.updates.find(x=>x.target===state.target);
 const use=!!r.signal_date,advance=e.advance_date,abs=x=>Math.abs(x-r.first);
 const reason=use?T('Advance goods plus the median gap from six previous pairs.','先行货物差额加上最近六对已公布数据的差额中位数。'):e.status==='omitted'?T('No advance report arrived. The historical estimate stands.','本月没有先行报告，保留历史模型的估计。'):e.status==='simultaneous'?T('The goods report appeared with the target. No early signal.','货物先行报告与总差额同时公布，无法提前使用。'):T('The report came too late. Keep the history-only value.','先行报告晚于截止日，保留历史模型的估计。');
 const events=[
  [r.latest_issue_date,0,tick(r.latest_issue_date+T(' · FT900',' · 月报'),fmt(r.history),T('Latest available issue covers ','最新能用的月报为 ')+r.latest_issue+T('. Forecast horizon = ','，距目标月的步长为 ')+r.horizon+T('.','。'))],
  [r.cutoff,2,tick(r.cutoff+T(' · Brief',' · 交付简报'),fmt(r.updated),reason,'current')],
  [e.released,3,tick(e.released+T(' · First release',' · 初值'),fmt(r.first),T('Observed ','比截止日晚 ')+r.days_remaining+T(' calendar days after the deadline.',' 个日历日公布。'))]
 ];
 if(advance)events.push([advance,1,tick(advance+T(' · Advance goods',' · 先行货物差额'),use?fmt(e.observed_goods):T('Too late','未采用'),use?T('Adjustment from the six earlier gaps is ','此前六组口径差的中位数为 ')+signed(r.updated-e.observed_goods)+T('.','。'):T('Shown after the fact. This input was unavailable.','事后才知道该数据，未用于本次决策。'))]);
 const flow=events.sort((x,y)=>x[0].localeCompare(y[0])||x[1]-y[1]).map(v=>v[2]).join('');
 downloadRows=clean(rows.map(x=>({...x,release_date:D.updates.find(u=>u.target===x.target).released,abs_history:Math.abs(x.history-x.first),abs_updated:Math.abs(x.updated-x.first)})));
 return intro(T('01  /  First release of goods and services','01  /  货物与服务总差额初值'),T('What could the briefing team know by day '+state.day+'?','月末后第 '+state.day+' 天，简报能用上哪些信息？'),T('Estimate the US trade balance after the month has ended, before the first official figure. Compare two forecasts due on the same date. Negative values indicate a deficit. All amounts are in billions of US dollars.','目标月已经结束，官方总差额尚未公布。比较同一天必须交付的两份估计，看货物先行报告能帮多大忙。负值代表逆差，金额单位为十亿美元。'))+
 tools(...policy(),menu('target',T('Inspect a month','逐月检查'),rows.map(x=>[x.target,x.target])))+
 layout(panel(heading(T('94 monthly decisions','94 次月度决策'),exportLink())+
 stats(stat(T('History-only MAE','历史模型 MAE'),fmt(s.history_mae),models()[state.model]),stat(T('Updated MAE','更新后 MAE'),fmt(s.updated_mae),s.timely+T(' signals available',' 期有先行数据'),'accent'),stat(T('Error reduction','误差降幅'),pct(1-s.updated_mae/s.history_mae,1),T('Same deadline','相同截止日')))+
 '<h3>'+T('Absolute error after the update','更新后的绝对误差变化')+'</h3>'+shares(s)+divider+
 table([T('Day','日期'),T('Signals','先行数'),T('History','原 MAE'),T('Updated','新 MAE'),T('Notice¹','提前量¹')],scores.map(z=>['+'+z.day,z.timely+' / '+z.n,fmt(z.history_mae),fmt(z.updated_mae),z.median_days_remaining+T(' days',' 天')]),scores.indexOf(s))+
 cap(T('¹ Median days from the deadline to the first FT900 publication. MAE is mean absolute error across January 2019 to October 2026.','¹ 从截止日到 FT900 初值发布的天数中位数。MAE 为 2019 年 1 月至 2026 年 10 月的平均绝对误差。'))+
 note(T('In April 2025 the report arrived on day 30. Compare days 28 and 30.','2025 年 4 月的先行报告在第 30 天才公布。可切换到第 28 天和第 30 天比较。')),'ledger'),
 panel(heading(r.target+T('  /  What arrived when','  /  发布日历'))+'<div class="flow">'+flow+'</div>'+
 tip('<b>'+T('Absolute error','当月绝对误差')+' &nbsp; '+fmt(abs(r.history))+' → '+fmt(abs(r.updated))+'</b><br>'+T('Both forecasts are scored against the first total.','两份预测均以首次公布的总差额为评分依据。'))+
 cap(use?T('Earlier pairs used for the adjustment · ','调整所用的历史月份 · ')+e.pair_months_6.split('|').join(' / '):T('The fallback uses the latest available monthly issue. Later changes never enter this decision.','回退时只用当时已发布的最新月报，之后的修订不会进入这次决策。'))+divider+
 options('target',T('Compare release calendars','比较不同的发布时间'),[['2025-01',T('Jan 2025','2025 年 1 月')],['2025-04',T('Apr 2025','2025 年 4 月')],['2019-01',T('No report','缺报')],['2025-12',T('Simultaneous','同时公布')]])),'equal');
}
function dispatch(){
 const rows=D.notice.filter(match), all=rows.find(r=>r.sample==='all'), dropped=rows.filter(r=>r.sample==='omit');
 const yearly=rows.filter(r=>r.sample==='year'), s=dropped.find(r=>r.year===state.omit),limits=take(dropped,'reduction_pct');
 const choices=D.notice.filter(r=>r.model===state.model&&r.sample==='all');
 downloadRows=clean(rows);
 return intro(T('02  /  Dispatch and sensitivity','02  /  交付时点与敏感性'),T('Can the same estimate go out earlier?','同一份估计，能不能更早交付？'),T('Send the updated figure when advance goods appear. If no signal arrives by the cutoff, send the latest history-only estimate at the deadline. The gap adjustment already uses only pairs available before the signal.','先行数一发布就交付更新稿。到截止日仍没有先行数，就交付历史模型的估计。口径调整只用了先行数发布之前已有的配对数据，所以提前发送不改变预测值。'))+
 tools(...policy(),menu('omit',T('Omit this target year from scoring','评分时剔除目标年份'),dropped.map(x=>[x.year,x.year])))+
 layout(panel(heading(T('A week of notice','至少提前一周'),exportLink())+
 stats(stat(T('Fixed deadline','固定截止日'),all.deadline_week+' / 94',T('At least 7 days','提前至少 7 天')),stat(T('Prompt dispatch','先行数到即交付'),all.prompt_week+' / 94',T('At least 7 days','提前至少 7 天'),'accent'),stat(T('Earlier briefs','更早交付'),all.early+' / 94',all.calendar_days_saved+T(' days in total',' 个日历日合计')))+
 table([T('Deadline','截止日'),T('Fixed¹','固定¹'),T('Prompt¹','即交¹'),T('7+ days²','至少 7 天²'),T('MAE','MAE')],choices.map(r=>['+'+r.day,r.deadline_median,r.prompt_median,r.prompt_week+' / 94',fmt(r.updated_mae)]),choices.findIndex(match))+
 cap(T('¹ Median days before the first total. ² Briefs sent promptly with at least seven days of notice. Processing is assumed to finish the same calendar day.','¹ 距首次公布总差额的天数中位数。² 采用提前交付方式时，至少留出 7 天的次数。假设报告可在当日处理完毕。'))+
 note(T('Across the full sample, ','全部月份中有 ')+(all.n-all.signals)+T(' months with no signal by this deadline account for ',' 个月在截止日还不能更新，贡献了更新后总绝对误差的 ')+pct(all.fallback_abs_error_sum/(all.updated_mae*all.n),1)+T(' of total updated absolute error.','。')),'ledger'),
 panel(heading(T('Does one year drive the result?','结果是否依赖某一年？'))+
 stats(stat(T('All months','全部月份'),fmt(all.reduction_pct,1)+'%',T('Reduction in MAE','MAE 降幅')),stat(T('Omit ','剔除 ')+state.omit,fmt(s.reduction_pct,1)+'%',s.n+T(' months left',' 个月保留'),'accent'))+
 table([T('Year','目标年'),T('N','月数'),T('History','原 MAE'),T('Updated','新 MAE'),T('Omit year¹','剔除后¹')],yearly.map((z,i)=>[z.year,z.n,fmt(z.history_mae),fmt(z.updated_mae),fmt(dropped[i].reduction_pct,1)+'%']),yearly.findIndex(r=>r.year===state.omit))+
 cap(T('¹ MAE reduction on all other years. Only scores are omitted. Historical inputs remain unchanged. The 2026 archive ends in October.','¹ 最后一列为其余年份合计的 MAE 降幅。只剔除评分记录，保留当时可用的历史输入。2026 年只统计到 10 月。'))+
 tip(T('Across eight omissions the reduction spans ','逐年剔除后，降幅范围为 ')+fmt(Math.min(...limits),1)+'% – '+fmt(Math.max(...limits),1)+'%'+T('. This is a sensitivity check, with no probability attached.','。这是敏感性检查，不能视作概率区间。'))),'equal');
}
function comparison(){
 const ev=D.point_scores.filter(scoreSubset),dev=D.point_scores.filter(r=>r.sample==='development'&&r.horizon==='all');
 const yearly=D.point_scores.filter(x=>x.model==='sarima'&&x.sample===state.outcome&&x.horizon!=='all');
 const m=ev.find(r=>r.model==='median6'), b=ev.find(r=>r.model==='sarima');
 const sorted=[...ev].sort((x,y)=>x.mae-y.mae);
 const baseline=sorted.map(x=>dev.find(r=>r.model===x.model).mae);
 downloadRows=sorted.map((r,i)=>({...r,development_pooled_mae:baseline[i]}));
 return intro(T('03  /  Rolling origins','03  /  滚动预测'),T('Which model held up in later years?','开发期最好的模型，在后续月份还好吗？'),T('Seven methods competed on 2012–17 targets across four horizons. The six-month median won. Hold that choice fixed and test later releases using only the monthly tables available at each forecast date.','先在 2012 至 2017 年的四个步长上比较七种方法，合并误差最低的是六个月中位数。固定这一选择，按每次预测当日能拿到的月报滚动检验。'))+
 tools(horizon(),samples())+
 layout(panel(heading(T('Mean absolute error','平均绝对误差'),exportLink())+
 stats(stat(T('Selected median','入选的中位数'),fmt(m.mae),units(),'accent'),stat('SARIMA',fmt(b.mae),units()),stat(T('Scored forecasts','计分预测数'),b.n,state.h==='all'?T('4 per target month','每个目标月 4 次'):T('1 per target month','每个目标月 1 次')))+
 table([T('Method','方法'),T('Dev. pooled','开发期合并'),T('MAE','MAE'),'RMSE',T('Bias','偏差')],sorted.map((r,i)=>[models()[r.model],fmt(baseline[i]),fmt(r.mae),fmt(r.rmse),signed(r.bias)]),sorted.indexOf(m))+
 cap(T('Sorted by MAE on the chosen sample. Development stays pooled. Positive bias understates a deficit. The blend averages the latest balance and the trailing 12-month mean.','按当前样本 MAE 排序。开发期始终合并所有步长。正偏差代表低估逆差。等权组合取最新值与过去 12 个月均值的平均。')),'ledger'),
 panel(heading(T('When did the forecast arrive?','预测实际出具时间'))+
 table([T('Step','步长'),T('Before¹','月前¹'),T('During¹','月中¹'),T('After¹','月后¹'),T('Lead²','提前量²')],D.timing_summary.map(r=>[r.horizon,r.before_start,r.within_month,r.after_close,r.median_days_to_release]),D.timing_summary.findIndex(r=>String(r.horizon)===state.h))+
 cap(T('¹ Forecasts made before, during and after the target month. ² Median days before publication. Timing always uses all 94 target months.','¹ 分别为目标月开始前、当月内和结束后出具的预测数。² 距初值公布的天数中位数。日历统计固定使用 94 个月。'))+
 note(T('Every one-step forecast was made after the target month ended. The twelve-step forecasts had a median 300 days until the month began.','全部一步预测都发生在目标月结束之后。十二步预测距目标月开始的时间中位数为 300 天。'))+
 divider+'<h3>'+T('SARIMA by step','各步长的 SARIMA 误差')+'</h3>'+yearly.map(x=>mini('h = '+x.horizon,x.mae/Math.max(...take(yearly,'mae')),fmt(x.mae),String(x.horizon)===state.h?'var(--alt)':'var(--accent)')).join('')+
 cap(T('Only 82 months have a later value 12 reports away. Both paired samples use the same predictions.','有 82 个月能找到 12 期后的修订值。两份配对样本使用完全相同的预测。'))),'equal');
}
function bands(){
 const rows=D.interval_scores.filter(scoreSubset),r=rows.find(v=>v.rule===state.rule),g=rows.find(v=>v.rule==='gaussian');
 const widths=Math.max(...take(rows,'mean_width')),descs={
  gaussian:T('Forecast variance from the fitted state-space model. Parameters are treated as known.','使用状态空间模型的预测方差，把估计参数视为已知。'),
  errors36:T('The radius is the largest absolute error among the last 36 eligible forecasts. This rule won on the development median and is applied here to SARIMA.','取最近 36 个已知绝对误差的最大值作为半径。开发期按中位数模型的区间评分选出该规则，此处把它用于 SARIMA。'),
  errors60:T('Use the 58th of 60 absolute errors, ordered from smallest to largest, at this step.','同一步长下，取最近 60 个绝对误差从小到大排列的第 58 个。'),
  scaled60:T('Scale errors by the root mean square of past monthly changes at each forecast date, then restore the current scale.','各次误差先除以预测当日已知的月度变动均方根，再按当前的波动还原尺度。'),
  signed39:T('Use the smallest and largest of the last 39 signed errors, extending either endpoint to the point estimate if necessary.','用最近 39 次有符号误差的最小和最大值作为边界，必要时把区间延伸至中心点。')
 };
 downloadRows=rows;
 return intro(T('04  /  Nominal 95% prediction intervals','04  /  名义 95% 预测区间'),T('How much width buys better coverage?','多宽的区间才能覆盖更多结果？'),T('Keep the SARIMA point forecasts fixed. Each past error enters a rolling window only once its first publication is available. Lower interval scores reward narrow intervals and penalise misses.','保持 SARIMA 点预测不变。只有初值已经公布的历史误差才能进入相同步长的滚动窗口。区间评分越低越好，区间过宽和未覆盖都会受到惩罚。'))+
 tools(horizon(),samples(),menu('rule',T('Inspect interval','观察区间'),Object.entries(rules())))+
 layout(panel(heading(T('Coverage and cost','覆盖率与代价'),exportLink())+
 stats(stat(T('Coverage','覆盖率'),pct(r.coverage,1),r.hits+' / '+r.n,'accent'),stat(T('Mean width','平均宽度'),fmt(r.mean_width),units()),stat(T('Mean score','平均评分'),fmt(r.interval_score),T('Lower is better','越低越好')))+
 table([T('Interval','区间'),T('Coverage','覆盖率'),T('Width','宽度'),T('Score','评分')],rows.map(x=>[rules()[x.rule],pct(x.coverage,1),fmt(x.mean_width),fmt(x.interval_score)]),rows.indexOf(r))+
 note(descs[r.rule])+cap(T('Score = width + 40 × distance outside the interval. A hit adds no penalty. Units are billions of US dollars.','评分 = 宽度 + 40 × 观测值到区间的距离。命中时额外惩罚为零。单位为十亿美元。')),'ledger'),
 panel(heading(T('What did the interval miss?','落在区间外的结果'))+
 stats(stat(T('Below the band','低于下界'),r.below,T('Larger deficit','逆差更大')),stat(T('Above the band','高于上界'),r.above,T('Higher balance','差额更高')))+
 '<h3>'+T('Average width by method','各方法的平均宽度')+'</h3>'+rows.map(x=>mini(rules()[x.rule],x.mean_width/widths,fmt(x.mean_width),x===r?'var(--accent)':'#91a8bd')).join('')+
 tip(T('Coverage vs Gaussian','相对高斯区间的覆盖率变化')+' &nbsp; <b>'+signed(100*(r.coverage-g.coverage),1)+T(' pp',' 个百分点')+'</b> · '+T('Width ','宽度 ')+signed(r.mean_width-g.mean_width))+
 cap(T('Successive errors can be dependent. These observed rates carry no distribution-free guarantee. Coverage refers to a single forecast, and several horizons share the same observed month.','相邻误差可能相关，观察到的覆盖率没有分布无关的保证。区间针对单次预测，不同步长会重复使用同一目标月。'))),'equal');
}
function vintage(){
 const rows=D.case_2025, key=state.edition, scores=D.case_2025_scores.filter(r=>r.model==='sarima');
 const isHit=r=>r[key]>=r.gaussian_lo&&r[key]<=r.gaussian_hi,s=scores.find(x=>x.outcome===key),first=scores[0];
 const values=take(rows,key),err=rows.map(r=>Math.abs(r.sarima-r[key])),idx=err.indexOf(Math.max(...err));
 const series=[{label:editions()[key],values,color:'var(--accent)'},{label:'SARIMA',values:take(rows,'sarima'),color:'var(--alt)'},{label:T('Gaussian upper','高斯上界'),values:take(rows,'gaussian_hi'),dash:true,color:'#71869a'},{label:T('Gaussian lower','高斯下界'),values:take(rows,'gaussian_lo'),dash:true,color:'#96a8b5'}];
 downloadRows=rows.map((r,i)=>({target:r.target,issued:r.issued,horizon:r.horizon,edition:key,observed:r[key],sarima:r.sarima,lower:r.gaussian_lo,upper:r.gaussian_hi,absolute_error:err[i],covered:Number(isHit(r))}));
 return intro(T('05  /  One forecast date','05  /  固定预测日'),T('How do revisions change the score?','同一份预测，为什么分数会变？'),T('A single model fitted to the December 2024 issue published on 5 February 2025 forecasts January through December. January had already ended. Change the edition used to score the path and keep the predictions fixed.','以 2025 年 2 月 5 日发布的 2024 年 12 月月报为起点，一次拟合预测 2025 年 1 月至 12 月。当时 1 月已经结束。下方只切换评分所用的统计版本，固定所有预测。'))+
 tools(options('edition',T('Score against FT900 reference issue','评分使用的 FT900 统计期'),Object.entries(editions())))+
 layout(panel(heading(T('2025 balance · USD billions','2025 年差额 · 十亿美元'),exportLink())+
 stats(stat(T('Path MAE','全年 MAE'),fmt(s.mae),T('12 months','12 个月'),'accent'),stat(T('Gaussian hits','高斯区间命中'),s.gaussian_hits+' / 12',T('Nominal 95%','名义 95%')),stat(T('Change in MAE','MAE 变化'),signed(s.mae-first.mae),T('Relative to first','相对首次公布')))+
 trend(T('Official balance and a fixed forecast','官方差额与固定预测'),rows.map((r,i)=>innerWidth<550&&i%2?null:r.target.slice(-2)),series,-160,0,x=>fmt(x,0),idx)+
 cap(T('The vertical marker shows the largest absolute error. Months run left to right from January to December.','竖线表示误差最大的月份。横轴从 1 月到 12 月。'))+
 note('<b>'+rows[idx].target+' · '+fmt(err[idx])+'</b> '+T('absolute error. The February, June and October labels identify reference issues published in 2026. None is a permanent final balance.','为该月绝对误差。2、6、10 月表示 2026 年发布的不同统计期，数值仍可能再次修订。'))),
 panel(heading(T('Monthly audit','逐月对照'))+table([T('Month','月'),T('Observed','观测值'),T('Forecast','预测值'),T('Hit','命中')],rows.map(r=>[r.target.slice(5),fmt(r[key]),fmt(r.sarima),isHit(r)?T('Yes','是'):T('No','否')]),idx)+cap(T('Each month uses a different forecast horizon. These twelve errors share the same fitted model.','不同月份的预测步长不同，这 12 个误差共享同一次模型拟合。'))));
}
function page(){return ({deadline,dispatch,models:comparison,bands,vintage})[state.page]()}
