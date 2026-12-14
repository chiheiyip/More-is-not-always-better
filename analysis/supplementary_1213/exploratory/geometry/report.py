from common1213 import *
from html import escape
import zipfile
def get(n):return df(next(data.glob(n+'_*.csv')))
# The prose below quotes numbers from these tables (finding: hard-coded text can go stale).
prose_checked(Path(__file__).with_suffix('.prose_tables.json'),data,sorted(p.name for p in data.glob('[GST]0*.csv')))
def table(head,rows):
 return '<div class="wrap"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def fmt(x):return f'{x:+.2f}'.replace('-','−')
def pv(x):return '&lt;0.001' if x<.001 else f'{x:.3f}'
def est(r):return f'{fmt(r.difference)} [{r.t_low:.2f}, {r.t_high:.2f}]'
names={'Background':'背景','Table':'球桌','Equipment':'器材','Window':'窗户'}
a=get('T04').query("rule=='gap250'")
t=get('T03').query("rule=='gap250' and layer=='all'")
s=get('S04')
sp=get('S02').query("method=='ray'")
def chk():
 assert a.n_from_source.sum()==1851 and s.shape[0]==31
 for c in ['C0','C1']:
  o=sp[sp.Complexity==c].set_index('region')
  assert np.isclose(o.loc['observed','difference'],get('T07').query("Complexity==@c and Measure=='Window_s'").Estimate.item())
  assert np.isclose(o.loc['fixed75','difference'],s.query("Complexity==@c and item=='Window_seconds'").difference.item())
 assert get('G05').max_absolute_error.max()<1e-7
 assert not (get('G07').significance_switch.any() or get('G06').significance_switch.any())
chk()
h="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>1213 眼动补充分析 · 注视转移与立体角</title>
<style>body{margin:0 auto;max-width:940px;padding:28px 5%;font:16px/1.75 'Microsoft YaHei',sans-serif;color:#182f42;background:#fbfcfe}h1,h2,h3{line-height:1.4;color:#103854}h2{margin-top:38px;padding-top:16px;border-top:2px solid #bad1dc}small,.note{color:#4c6171;font-size:14px}a{color:#056a73}nav{display:flex;gap:20px;flex-wrap:wrap}aside,blockquote{margin:16px 0;background:#e5f4f0;border-left:5px solid #17816f;padding:14px 20px}blockquote{background:#edf2f8;border-color:#27658a;line-height:1.55;font-family:Georgia,serif;font-size:17px}table{font-size:14px;text-align:right;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:7px 10px;white-space:nowrap;border-bottom:1px solid #d5e0e3}th{background:#163d55;color:white}td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#ecf3f6}.wrap{overflow:auto}.bar{display:flex;height:26px;margin:4px 0 12px;color:white;line-height:26px;font-weight:bold;font-size:13px;text-align:center}.bar span{background:#11756b}.bar b{background:#476b90}.file{font-family:Consolas,monospace;font-size:14px} @media print{body{padding:0;font-size:11pt}h2,h3{break-after:avoid}table,blockquote,.bar,aside{break-inside:avoid}td,th{padding:4px;font-size:9pt}*{print-color-adjust:exact}nav{display:none}}</style>
<header><small>1213 重导数据　/　探索性补充分析　/　2026-12-13　/　独立目录 01</small>
<h1>看窗户之前，参与者在看哪里？</h1>
<aside><b>看窗前最常看的是背景。窗户扩大后，同一片空间也确实被看得更久。</b>低复杂度场景里，背景与窗区的双向切换增加最明显。高复杂度场景里，窗户覆盖了不少原本已有人看的背景，新增时间的具体来源难以确定。没有充分证据把窗户多出的时间归因于球桌被分走的注意力。</aside></header>
<nav><a href="#seq">前一眼</a><a href="#space">同一片空间</a><a href="#solid">立体角校正</a><a href="#paper">论文及回复</a><a href="#files">数据表</a></nav>
<p class="note">以 1213 新导出替换后的 684 份 CSV 为准，逐份 SHA-256 与更正记录相符且互异。按既有主分析筛选保留 47 人、434 试次。以下 C0 为低复杂度，C1 为高复杂度，15、45、75 表示窗墙比百分数。背景指有效画面中窗户、球桌及器材之外的全部区域，无法再区分墙、地面和天花板。</p>
<h2 id="seq">01　看窗前的最后一个注视点</h2>
<p>60,683 次有效场景注视中有 4,842 次落在窗户。2,139 次为连续看窗。其余 2,703 段中，1,851 段能确认从其他区域进入，852 段因开头或序列中断等原因来源不明。已知来源中，背景 1,601 次（86.5%），球桌 126 次（6.8%），器材 124 次（6.7%，仅 C1 有）。把来源不明也算进分母，已确认来自背景的占 59.2%。</p>"""
rows=[]
for (c,w),g in a.groupby(['Complexity','WWR']):
 n=g.set_index('source').n_from_source
 rows.append([f'{c} · {w}%',int(n.Background),int(n.Table),int(n.Equipment) if c=='C1' else '—',int(n.sum()),int(g.unknown_n.iloc[0]),f'{n.Background/n.sum():.1%}'])
h+=table('条件|背景→窗|球桌→窗|器材→窗|已知合计|未知|已知中来自背景',rows)
h+='<p>上表按事件计数，背景占画面大，作为前一眼的机会也多。下表改为每人先汇总再配对。每试次进入次数含零，转窗概率的分母为从该区域出发的全部可用相邻注视对，含仍看原区域的情况。没有出发机会的条件不参与概率比较。</p>'
rows=[]
for r in t[t.metric=='next_window_pct'].itertuples():
 c,k=r.Complexity,r.source
 y=t.query("Complexity==@c and source==@k and metric=='entries_per_trial'").iloc[0]
 rows.append([c+' · '+names[k],f'{y.WWR15:.2f} → {y.WWR75:.2f}',fmt(y['diff']),f'{r.WWR15:.2f}% → {r.WWR75:.2f}%',r.pairs,pv(r.p_Holm_5)])
h+=table('前一区域|次数 15→75|增加次数|转窗概率 15→75|概率配对人数|概率 Holm p',rows)
h+="""<p>按各场景实际边界，五条路径进入次数均增加。C1 在 75% 时，单次器材注视后转窗的比例为 7.75%，背景为 7.01%。两者分母和可配对样本有别，不能据此断定器材更容易引发转移。反向也常见，全部条件共 1,618 次窗→背景、145 次窗→球桌、109 次窗→器材。</p>
<p class="note">按设备导出的注视序号与时间戳连接同一试次内相邻事件，双方均在画面内，序号连续，前一注视末样本到下一注视首样本间隔 ≤250 ms。只有从非窗到窗才计为一次进入。此间隔为本次探索性选取，不能等同于扫视持续时间。100、500 ms、仅序号连续、250 ms 且跨接期间无无效双眼样本或超过 25 ms 的采样间断四种复核下，已知来源中背景占 84.9%–87.5%。严格规则仅能识别 886 次，详见 T08。T03 的来源对应后续连续看窗时长，不代表从该来源损失的时间。<a href="https://search.r-project.org/CRAN/refmans/eyeRead/html/AOItransition.html">AOI 转移矩阵的一般定义</a>。</p>
<h2 id="space">02　固定边界后，注视变化还剩多少？</h2>
<p>各条件按原 AOI 计算的每人配对平均变化（75% 减 15%，秒/试次，两种复杂度各 40 人，方括号为未校正 95% 配对 t 区间）。以重导版 R01i 为准。</p>"""
orig=get('T07')
rows=[]
for k,v in names.items():
 line=[v]
 for c in ['C0','C1']:
  g=orig[(orig.Measure==k+'_s')&(orig.Complexity==c)]
  line.append('—' if g.empty else f'{fmt(g.Estimate.item())} [{g.CI95Low.item():.2f}, {g.CI95High.item():.2f}]')
 rows.append(line)
h+=table('实际区域|C0|C1',rows)
h+="""<h3>把大窗的轮廓放回小窗画面</h3>
<p>以同一轮、同一复杂度的 75% 窗区作为固定范围。小窗时，落在这片范围的注视有一部分原先计入背景。比较两种条件在这片固定范围内的总时长，能减弱边界扩大本身带来的影响。</p>
<p><b style="color:#11756b">绿色　固定范围内增加的时间</b>　<b style="color:#476b90">蓝色　改用大窗轮廓后小窗基线增加的时间</b></p>"""
for c in ['C0','C1']:
 d=sp[sp.Complexity==c].set_index('region')
 total=d.loc['observed','difference'];inc=d.loc['fixed75','difference'];part=total-inc
 h+=f'<b>{c}　原窗区增量 {total:.2f} 秒</b><div class="bar"><span style="width:{inc/5.5:.2%}">{inc:.2f} 秒</span><b style="width:{part/5.5:.2%}">{part:.2f} 秒</b></div>'
h+="""<p>这是一种按大窗边界进行的算术拆分，两段颜色不能解释为因果贡献。C0 固定范围内从 2.26 增至 6.23 秒，C1 从 3.70 增至 5.49 秒。只看小窗时属于背景、大窗时属于窗户的那一片，C0 从 1.42 增至 5.80 秒，C1 从 3.01 增至 5.12 秒。共同窗区的平均时间反而分别少约 0.47 和 0.45 秒。其他覆盖及未覆盖部分单列在 S02。总有效场景注视时间也有变化，因此各区域增减无需等额。</p>
<h3>把所有区域边界都固定在 75% 场景</h3>"""
rows=[]
for r in s[s.family.isin(['seconds','in'])].itertuples():
 k,f=r.item.split('_')
 rows.append([r.Complexity+' · '+names[k]+('→固定窗区' if f=='in' else ''),'进入次数' if f=='in' else '秒',est(r),pv(r.p_holm)])
h+=table('固定区域|指标|配对差及 95% 区间|Holm p',rows)
h+="""<p><b>C0</b> 背景→固定窗区增加 2.95 次，反向增加 2.90 次。球桌时间在固定大窗场景的球桌边界下减少 1.85 秒，未校正区间刚好排除零，但校正后 p = 0.168。改用小窗场景球桌边界得到 −1.67 秒 [−3.41, 0.08]。应报告下降的可能性，避免写成球桌注视肯定不变。</p>
<p><b>C1</b> 背景和器材→固定窗区分别多 0.56、0.54 次，校正后均缺乏明确证据。背景转向固定窗区的条件概率增加 1.54 个百分点，校正后 p = 0.049，严格规则下仅增 0.66 个百分点，区间跨零。不能把某一来源认定为主因。两种条件所有来源的进入减返回次数变化均未通过校正。</p>
<p class="note">S01–S04 用同轮次的全景射线配准四对底图。以独立于射线拟合的底图间直接匹配作核对，各对中位残差 1.22–3.40 像素，球桌交并比 0.923–0.968，小窗掩膜落在大窗内的比例 89.0%–97.1%。用直接配准和五折拟合再算，固定范围增量 C0 为 3.93–4.02 秒，C1 为 1.74–1.81 秒。映射到有效画面之外的原注视单列，平均每试次不足 0.07 秒（主配准）。固定区域表示场景方向，无法反映头显当时朝向。</p>
<p class="note">各人各条件先平均可用轮次，再配对。条件概率先合并本人同条件的分子、分母。T03、S02、S03 含按参与者重抽 10,000 次的百分位区间，S04 另列配对 t 区间。双侧检验用 50,000 次参与者配对符号翻转，同一指标两种复杂度共 5 条路径做 Holm 校正，固定区域时长按 7 项校正。检验均为事后探索，未跨所有指标、阈值和配准方法整体校正。配对比较没有额外调整呈现顺序等协变量。</p>"""
h+="""<h2 id="solid">03　立体角校正是否改变统计判断？</h2>
<p><b>面积数值有改变，主要统计判断保留。</b>每个 AOI 的面积均除以同幅底图的有效画面面积。球桌占比平均由 1.95% 增至 3.21%。窗户在 15%、45%、75% 条件下分别从 1.10%、3.21%、5.38% 变为 1.07%、3.15%、5.29%。面积富集取注视时间占比除以面积占比的自然对数。</p>"""
rows=[]
for r in get('G07').query("outcome=='LogWindowEnrichment'").itertuples():
 rows.append([r.contrast.replace('WWR',''),f'{r.pixel:.4f}',f'{r.ray:.4f}',f'{r.min10:.4f}–{r.max10:.4f}'])
h+=table('窗户富集比较|原像素 Holm p|立体角 Holm p|10 套几何设定范围',rows)
h+="""<p>边际比较中仅 75% 高于 45%，立体角校正后的对数差为 +0.308，Bonferroni 同时区间 [0.038, 0.577]。75% 和 15% 的窗户总时长差异与单位面积的富集差异回答不同问题。后者不能支持随窗墙比单调上升。球桌富集及两区对数富集差的三组边际比较均未通过 Holm。</p>"""
rows=[]
for r in get('G06').query("pixel<0.05 and term!='(Intercept)'").itertuples():
 rows.append([{'LogWindowEnrichment':'窗户富集','LogTableEnrichment':'球桌富集','AdjustedCompetition':'球桌减窗户富集'}[r.outcome],r.term,pv(r.pixel),pv(r.ray)])
h+=table('模型项|系数|像素 BH q|立体角 BH q',rows)
h+="""<p class="note">沿用 1213 的 Family B 混合模型、参与者随机截距、交互、协变量和零值规则。CR2 稳健检验每项跨三个结果做 BH 校正。含交互时，参考组系数不等于跨组边际比较。像素基准复算与重导版 Stage 2 的 45 项 q 值最大绝对差小于 10⁻¹⁰。10 套几何设定包括逐图主拟合、共享内参、中心假设、两档焦距和五个分折拟合。与像素基准相比，按 0.05 判断的 42 个非截距项和 9 个边际比较均未翻转。全部模型覆盖 47 人，球桌、窗户和二者差分别有 396、371、336 个试次。窗户零注视 63 个（45、17、1），保留于时长及次数，取对数时排除相应零值，不补常数。</p>
<h3>几何验证能支持到哪一步</h3>
<p>12 张映射底图的有效掩膜面积与 R11 逐一一致。假定原 8192×4096 全景图为完整 360°×180° 等距圆柱图，先按针孔透视生成局部视图，再以 SIFT 特征和稳健单应变换拟合到底图。空间分块五折留出时，8,666 个候选匹配中，透视方案有 6,722 个误差不超过 3 像素，直接用展开经纬平面拟合有 3,349 个。透视方案各图中位残差 1.35–2.00 像素。这个比较支持使用局部透视近似，不能据此确定厂商的投影实现。</p>
<p>对底图像素中心 p = (x,y,1)，逆映射射线为 A p，采用单位球面雅可比 |det A| / ‖A p‖³ 作为每像素立体角权重。将掩膜内权重相加，除以有效底图的权重和，平均分母 2.326 sr。完整矩形积分与两球面三角形解析值的最大误差小于 1.7×10⁻⁷ sr，仅验证积分精度。参见 <a href="https://www.pbr-book.org/4ed/Cameras_and_Film/Projective_Camera_Models">投影相机模型</a>和<a href="https://mathworld.wolfram.com/SolidAngle.html">立体角定义</a>。</p>
<aside>特征点凸包平均覆盖约 24% 的有效底图，15% 窗区平均覆盖约 51%，部分面积依赖外推。没有独立验证初始朝向及逐时头姿，无法估算每人实际看得见各区域的时长。立体角作为补充敏感性分析保留，原像素口径一并报告。</aside>
<h2 id="paper">04　论文和回复建议</h2>
<p><b>主文建议。</b>窗墙比由 15% 提高到 75% 时，两种布置下窗户注视时长均增加。将两种条件映射到相同的大窗范围后，这一增量有所减小，仍为正值。低复杂度场景下，背景与窗区之间的注视切换更频繁。现有结果不足以确定窗户增加的注视来自球桌，也无法由自由观看行为推断打球表现。</p>
<p>保留更正后的图 7 和绝对时长表，在补充材料增加转移矩阵、边界对齐及面积模型。75% 条件下球桌占比仍高于窗户，C0 为 27.96% 对 13.56%，C1 为 19.13% 对 12.55%（不同条件按各自可用参与者平均）。差距缩小不等于注意力单向流失。R1-2 涉及的自评与个体内行为关联没有重新估计，这些分析不提供两者脱节的新证据。</p>
<h3>R1-1　绝对时间与注意分配 · 英文回复草案</h3>
<blockquote>We identified and corrected a duplicated export affecting 25 first-round C1W75 files and repeated the analyses using fresh exports. From 15% to 75% WWR, mean paired window fixation time increased by 5.34 s in C0 and 4.75 s in C1. Corresponding table changes were −1.54 s (95% CI −3.29 to 0.20) and −0.66 s (−2.28 to 0.95). Background fixation time decreased by 4.96 and 4.12 s, respectively. The background preceded 1,601 of 1,851 window entries with an identifiable origin. Another 852 window segments had no reliable predecessor. In an exploratory analysis holding the 75% window footprint fixed across conditions, increases in fixation time were smaller (+3.97 and +1.78 s). In C0, transitions between the background and this footprint increased in both directions. In neither layout did we find clear evidence of increased transitions from the table to the fixed footprint. These results support a change in gaze allocation but do not establish direct displacement of table viewing.</blockquote>
<h3>R1-3　面积和可见机会 · 英文回复草案</h3>
<blockquote>We compared the original pixel-area fractions with estimated solid-angle fractions over the valid mapped scene. We fitted a local perspective approximation to each of the 12 scene maps using the source panoramas under an equirectangular assumption. The estimated mean table fraction increased from 1.95% to 3.21%. Among trials with positive window fixation time (371 of 434), marginal window enrichment was higher at 75% than at 45% WWR (Holm-adjusted p = 0.019). The 75% versus 15% comparison remained inconclusive (p = 0.103). The 63 zero-window trials remained in the duration and count analyses. The geometric sensitivity analysis cannot establish individual visibility over time, as we could not independently verify the exact projection, initial orientation or continuous head pose.</blockquote>
<h2 id="files">05　汇总数据与核验表</h2>
<p class="note">T 为事件及时间，S 为固定边界，G 为面积，R13 为重拟合明细。压缩包仅收录本页和下列汇总表，逐试次文件、原始记录、运行日志和脚本留在本地。回复为草案，尚未写入或提交稿件。</p>"""
files=sorted(p for p in data.glob('*.csv') if not p.name.startswith('T01'))+sorted((out/'area_model').glob('R13*.csv'))
for f in files:
 h+='<div class="file"><a href="'+f.relative_to(out).as_posix()+'">'+escape(f.name)+'</a></div>'
h+='</html>'
page=out/'1213注视转移与立体角校正.html'
with page.open('x',encoding='utf8') as f:f.write(h)
with zipfile.ZipFile(out/'1213补充分析_仅报告及汇总表.zip','x',compression=zipfile.ZIP_DEFLATED) as pack:
 for p in [page]+files:pack.write(p,p.relative_to(out).as_posix())
print('ok',len(files),len(h))
