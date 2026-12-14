from reviewpoint import *
import zipfile
# The prose below quotes numbers from these tables (finding: hard-coded text can go stale).
prose_checked(Path(__file__).with_suffix('.prose_tables.json'),tables,['P25_summary.csv','candidate_QA.csv','side_check.csv','video_border.csv','sources.csv'])
p=df(tables/'P25_summary.csv')
def tb(head,rows):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
h="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>P25 · 动态视野验证</title>
<style>body{max-width:1020px;margin:auto;padding:28px 4%;font:16px/1.75 'Microsoft YaHei',sans-serif;background:#f8fafb;color:#18394b}h1,h2,h3{line-height:1.35}h2{padding-top:20px;border-top:1px solid #b0c7d0;margin-top:35px}aside{background:#e2f3ef;border-left:5px solid #04806f;padding:16px;margin:18px 0}aside.warn{background:#fff0dd;border-color:#aa620b}a{color:#006579}table{font-size:14px;text-align:right;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{white-space:nowrap;padding:7px 9px;border-bottom:1px solid #cedee5}th{background:#15384a;color:white}th:first-child,td:first-child{text-align:left}tr:nth-child(even){background:#e9f0f3}.scroll{overflow:auto}small,figcaption,.note{font-size:14px;color:#476277}.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));gap:15px}.points{grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:7px}figure{margin:0;padding:7px;background:white;border:1px solid #d4dfe4}figcaption{font-size:13px}svg{width:100%;height:auto;display:block}#ref:not(:checked)~.plots .original,#pano:not(:checked)~.plots .pano,#manual:not(:checked)~.plots .manual{display:none}label{padding-right:20px;font-weight:bold}summary{cursor:pointer;color:#07647b;font-weight:bold;padding:10px}nav a{margin-right:19px} @media print{figure,table{break-inside:avoid}h2,h3{break-after:avoid}*{print-color-adjust:exact}}</style>
<small>2026-12-13　/　1213 更正数据　/　P25 第一轮 C1　/　单人方法验证 · 内部核对</small>
<h1>录像能否还原参与者的动态视野？</h1>
<aside><b>能较准确地配准录下来的画面。尚无独立证据证明这就是头显实际双眼可视范围。</b> 三个场景共 2,787 帧。固定底图能复现已导出的 433 个注视事件的区域归类，但参与者转头时可看到底图之外的侧窗。限定在底图内的注视和整个房间的注视应分别报告。</aside>
<nav><a href="#accuracy">配准精度</a><a href="#side">侧窗叠图</a><a href="#time">可见时间</a><a href="#missing">未映射候选事件</a><a href="#method">方法与限制</a></nav>
<h2 id="accuracy">01　录像与底图重叠的部分能对多准？</h2>
<p>以第一轮高复杂度 C1 为固定条件，使用实际试次第 5、1、3 次。三份输入 CSV 的 SHA-256 已分别与 1213 更正清单核对。按原始录像时间戳计算帧间时间，完整画面合计 186.33 秒。15% 条件片头出现约 0.10 秒不完整画面，单列排除。下表为录像时钟，未替换原试次分析时间窗。</p>"""
h+=tb('WWR|试次|起止时间（秒）|时长（秒）|帧数|每帧最少拟合内点',[[f'{r.WWR}%',r.trial,f'{r.start:.3f}–{r.end:.3f}',f'{r.seconds:.3f}',r.frames,int(r.minInliers)] for r in p.itertuples()])
h+='<h3>检验 A　复现 aSee 已导出的注视位置</h3><p>从长记录的事件中心坐标和时间重新映射到同一张底图，再与导出坐标比较。误差为底图原生像素上的二维距离。P95 表示 95% 的点误差不超过该值。</p>'
h+=tb('WWR|AOI 一致数|中位误差 px|P95 px|最大 px|早一帧 P95|晚一帧 P95',[[f'{r.WWR}%',f'{r.nAgree}/{r.nExported}',*[f'{x:.2f}' for x in (r.medExportPx,r.p95ExportPx,r.maxExportPx,r.prev95,r.next95)]] for r in p.itertuples()])
h+='<p>这 433 个事件包括背景 345、窗户 64、球桌 10、器材 12、有效画面外 2。与同一设备导出的结果一致，只说明复现性。前后错开一帧会显著放大部分点的偏差。两项检查都没有提供眼球真实落点或头显光学边界的外部参照。</p><h3>检验 B　不使用待检查角点附近特征，重新拟合</h3>'
h+=tb('WWR|有检验点的帧/抽帧|可用图块/候选|中位误差 px|P95 px|窗区 P95 px|左右边缘 P95 px',[[f'{r.WWR}%',f'{r.nPatchFrames}/{r.nSample}',f'{r.nAccept}/{r.nPatch}',*[f'{x:.2f}' for x in (r.medPatch,r.p95Patch,r.p95WindowPatch,r.sideP95)]] for r in p.itertuples()])
h+="""<p>每 15 帧抽一帧，共 187 帧。在底图的窗户、球桌、器材周围选取角点，排除距检验点 65 像素内的配准特征后重新拟合，再用局部图块核对。170 帧有可测图块，9,486 个候选图块中有 9,337 个通过相关性和搜索边界检查。误差分位数仅描述能可靠匹配的图块，同帧多点不能当成独立参与者。左右边缘指在录像宽度最外侧各 15% 的可测点。</p>
<p class="note">6–7 px 是这次抽检观察到的误差量级。未设定合格线。无法可靠匹配、画面外推和单眼视场边缘的误差不能由上述数字推断。</p>
<h2 id="side">02　为什么原底图不能代表整排侧窗？</h2>
<p>每种窗墙比从抽帧中取录像中心最偏左和最偏右的画面。红线根据录像局部画面目视粗勾，蓝线来自独立读取的原始全景图窗角经几何变换后的预测，绿线为原有底图 AOI 在录像中的落点。勾选框可控制叠图。图中展示竖向中央裁片，数值按原帧扣除黑边后计算。</p>
<input type="checkbox" id="ref" checked><label for="ref" style="color:#00744a">绿 · 既有 AOI</label><input type="checkbox" id="pano" checked><label for="pano" style="color:#005caf">蓝 · 全景预测</label><input type="checkbox" id="manual" checked><label for="manual" style="color:#bd1435">红 · 录像粗勾</label>
<div class="plots">"""+(work/'figs.html').read_text('utf8')+"""</div>
<p>六张偏转画面中，原窗区仅覆盖画面内粗勾窗区的 12.5%–20.8%。全景预测与粗勾轮廓的交并比 IoU 为 0.939–0.993。这里以整排窗外框为界并含窗框，未区分玻璃与窗框。粗勾由本次分析者从半分辨率画面读取，约有数像素读数误差，未由第二位人员盲法标注。六帧有意选取偏转位置，不能代表全部帧的平均覆盖率。</p>
<h2 id="time">03　录像中能看到多久？</h2>
<p>以任意一部分出现在有效录像画面内为判断标准，按原底图三类 AOI 的合集分别估算。只要一张球桌或一段窗户可见，就算该类出现。右列另按原全景两侧完整窗框推算，分母为录像非黑边画面像素数，按帧持续时间加权。</p>"""
h+=tb('WWR|窗可见 s|球桌可见 s|器材可见 s|完整窗区平均画面占比|旋转模型复核',[[f'{r.WWR}%',*[f'{x:.2f}' for x in (r.videoWin_s,r.videoTable_s,r.videoEquip_s)],f'{r.screenWinFrac:.2%}',f'{r.altWinFrac:.2%}'] for r in p.itertuples()])
h+="""<p>每帧都有部分窗户、球桌和器材出现。即使看原窗户掩膜，三条件在最少时也分别有约 39%、39%、45% 的掩膜面积落在录像内。因此，单纯除以出现时间对这三个试次几乎没有新增信息。画面中窗户占比差异明显，有必要区分可见面积。这里算的是录像像素占比，不能将其写成头显实际视觉暴露量或立体角。</p>
<h2 id="missing">04　映射 CSV 能覆盖全部注视吗？</h2>
<aside class="warn"><b>不能从 433 个已导出事件的一致性推断覆盖了所有注视。</b> 在各试次首末已导出注视中点之间，长记录有 518 个 state=4 候选事件。另有 85 个在映射 CSV 中找不到对应注视编号与时点，投影都在底图矩形外。其中 84 个中心在录像有效区，另 1 个横坐标为负，未纳入候选窗区统计。</aside>"""
h+=tb('WWR|长记录候选|已导出|未对应|原窗区注视 s|候选侧窗次数|候选时长 s|再留 10 px 后 s',[[f'{r.WWR}%',r.nLong,r.nExported,r.nOutside,f'{r.oldWindowSeconds:.3f}',r.nPotentialWin,f'{r.potentialSec:.3f}',f'{r.secMargin10:.3f}'] for r in p.itertuples()])
h+="""<p>按长记录中心点落在全景窗框内、前后各一帧及固定内参旋转模型结论一致、录像中心坐标有效且存在双眼有效采样筛选。另列距预测边界 10 px 以上的敏感性结果，10 px 仅作扰动测试。75% 条件的 27 个候选在各检查下离边界均超过 20 px。核看时间点的画面，位置符合侧窗。这里只将长记录事件时长求和，不能直接加到原稿数字中。需先统一场景范围、事件筛选和所有条件的分母。复查此前间隔 ≤250 ms 的转移分析，P25 这三个试次没有已计入的相邻连接跨过这 85 个候选事件。</p>
<details><summary>展开 85 个未对应事件的录像位置核查图</summary><p>红圈表示长记录中心坐标，图像为对应帧上的局部裁片。第 35 个点超出画面。窗框边缘及靠近画面边缘的判定应保留不确定性。</p><div class="plots points">"""
for ix,w,j,t,x,y,u,v,url in json.loads((work/'review.json').read_text('utf8')):
 z=b.loc[ix-1];tag='画面外' if not z.in_video else '候选窗区' if min(z.d_full,z.d_prev,z.d_next,z.d_rotation)>0 else '其他或边界'
 h+=f'<figure><svg viewBox="0 0 396 250"><image href="data:image/jpeg;base64,{url}" width="396" height="250"/><circle cx="{u}" cy="{v}" r="14" fill="none" stroke="red" stroke-width="2"/><circle cx="{u}" cy="{v}" r="2" fill="red"/></svg><figcaption>#{ix} · {w}% · {tag}<br>{t:.3f} s · {z.dur_ms:.1f} ms</figcaption></figure>'
h+="""</div></details>
<h2 id="method">05　可信范围与复核方法</h2>
<ul><li>使用 1756×2072 MP4 的实际帧时间，逐帧与容器 stts 校验。以非黑区域的最大外轮廓估算固定黑边，187 张抽帧的掩膜与固定掩膜 IoU 最小 0.994（四舍五入）。稳定的黑边只界定录像输出范围。</li>
<li>逐帧 SIFT 特征匹配，描述子距离比 0.73，RANSAC 在原生底图上以 6 px 拟合单应变换。方向统一到录像中心的正深度一侧。15% 有 49 帧需要对矩阵做等价符号归一化，已用归一化结果复算并与旋转模型核对。原生底图 15% 和 75% 为 1744×2060，45% 为 1748×2064。</li>
<li>保留检验采用 37×37 图块、±12 px 搜索，相关峰至少 0.8 且不在搜索边界。另做四折空间留出，所有未清洗候选中 6 px 内的比例分别为 85.0%、89.9%、89.1%，包含特征误配。前后帧检查沿用已有恢复流程，选注视中点时刻及之后首帧。</li>
<li>原底图 AOI 按 4 px 间距采样。完整窗区根据原始 8192×4096 全景图外框角点、等距圆柱假设和前次逐图逆射线矩阵投影到录像，裁切至有效区域。以近似固定内参的纯旋转拟合作为对照。没有从录像独立标定头显光学参数。</li>
<li>本次仅 P25 第一轮 C1。其长记录缺少有效的逐时头姿，现有录像与记录不足以核实单眼或双眼、镜像裁切、畸变及真实可视边界。要把结果上升为头显实际可见时间，仍需同设备同设置的录制链路说明或视场标定，并在不同参与者、两种布置中留出独立标注验证。</li></ul>
<aside>论文中可将本次结果写成单人录像映射的可行性检验。现有统计应限定在已映射的固定底图范围。正式扩展到整排窗户之前，先对全景 AOI、长记录候选事件的有效性和偏转场景进行一致复核。没有替换任何试次或改写主分析。</aside>
<h3>主要数据表</h3>"""
for file in sorted(tables.glob('*.csv')):
 h+=f'<a href="tables/{file.name}">{file.name}</a>　'
h+='</html>'
page=root/'P25_三个窗墙比_动态视野验证.html'
with page.open('x',encoding='utf8') as f:f.write(h)
with zipfile.ZipFile(root/'P25_验证报告与数据表_内部核对.zip','x',compression=zipfile.ZIP_DEFLATED) as pack:
 for file in [page]+sorted(tables.glob('*.csv')):pack.write(file,file.relative_to(root).as_posix())
print(page.name,len(h))
