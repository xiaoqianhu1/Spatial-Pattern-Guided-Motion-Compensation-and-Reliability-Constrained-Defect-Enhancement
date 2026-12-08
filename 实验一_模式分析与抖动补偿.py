"""轮胎子口：共同变化补偿、二维多尺度气泡候选与受限增强。

PyCharm直接运行；依赖 numpy scipy tifffile pillow matplotlib scikit-learn joblib pandas。
YOLO对比另需 ultralytics opencv-python torch torchvision，扩展小波基线另需 PyWavelets。
默认paper_render只重绘已有结果，可用PAPER_ONLY_FIGURES选择编号；paper_full重算全纹理4.1—4.4；research沿用01/02的图像级划分，训练/验证后冻结阈值，再评估本轮测试集。
predict：DEPTH_PATH可为一张原始TIFF或文件夹，逐张匹配法向图。
analysis：运行共同与局部模式识别，输出模式到补偿增强设计对应关系。
mechanism：保留旧跨带留出和受控宽度注入；正式输出统一到outputs/step10_论文实验。
法向图仅用于标注与展示，绝不进入算法。原始data不写回。

公式：Z(y,x)=S(x)+a(y)+D(y,x)+噪声；这里只估计可观察的共同变化代理。
对多种行间隔l，q_l(y)=median_x[Z(y+l,x)-Z(y,x)]，固定竖向结构S(x)抵消。
用加权图最小二乘求a：min Σ w_l,y [a(y+l)-a(y)-q_l(y)]²，固定一个高度零点。
先减a，再估计每列静态基形；保留带正负号的分析残差R。
多尺度响应同时检查纵向和横向局部对比，不要求椭圆或逐点单调。
峰分区避免条纹把多个局部区域连成一块；正常样本参与候选评分。
增强只放大高可信正向证据，增益有上限，增强结果不作为真实几何测量值。
同一行任意两点高差在减共同项a后精确保留，但纵向真实形状仍取决于运动估计误差。
贯穿缺陷/占多数有效胎宽的变化与共同位移可能不可辨识，本工具不解决该情形。
"""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import csv, json, time, warnings, hashlib, tempfile, html, inspect
from datetime import datetime
import numpy as np
import tifffile
import joblib
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, uniform_filter, label, find_objects, distance_transform_edt, maximum_filter, watershed_ift
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components

# ==================== 所有日常参数在此修改 ====================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# research：训练/验证/本轮测试+报告；predict：分析单张/文件夹；compare：给已有研究结果补旧规则及不补偿消融。
RUN_MODE = 'paper_render'      # 只重绘选定图；重算全部实验改paper_full，单图预测改predict。
# PyCharm：将 RUN_MODE 改为 paper_ablation；也可传 --paper-ablation。
ABLATION_YOLO_EPOCHS = 16
ABLATION_YOLO_TILE = 384       # 分析网格像素，保持4×4块中位数网格的原始细节
ABLATION_TILE_OVERLAP = 128
ABLATION_YOLO_BATCH = 16
ABLATION_YOLO_DEVICE = '0'
ABLATION_NORMAL_TILES = 4      # 每幅训练正常图均匀抽取的负裁块数
ABLATION_PREP_WORKERS = 5
ABLATION_YOLO_WORKERS = 2
ABLATION_YOLO_WEIGHTS = 'yolo11n.pt' # 同一官方初始化，文件下载至系统临时目录
ABLATION_DETECTION_IOU = .50
ABLATION_REFERENCE_SCALE = (8, 8)  # 单向对照只用胎宽向；换算原图尺度为32×32像素
ABLATION_RECALL_SOURCE = (PROJECT_ROOT/'outputs'/'step10_论文实验'/'实验一'/'模块消融与YOLO'
                          /'20261201_134440')  # paper_recall 模式只读取本次实验的已训练权重
# 正式预处理对比：PyCharm将RUN_MODE改为paper_comparison，或命令行传--paper-comparison。
COMPARISON_SEEDS = (20261116, 20261117, 20261118) # 每种预处理独立训练三次，报告均值和样本标准差。
COMPARISON_RESUME_DIR = None   # 中断后填已有正式结果目录；核对协议后续跑，已完成模型不重训。
COMPARISON_MEDIAN_SIZE = 3     # 分析网格3×3，约原始12×12像素；无效值不参与窗口中位数。
COMPARISON_PCA_RANK = 1        # 每幅图逐列中心化后去除第一低秩分量，不对齐不同图的波形。
COMPARISON_RPCA_LAMBDA_SCALE = 1.0 # PCP稀疏惩罚为此值/sqrt(max(H,W))。
COMPARISON_RPCA_TOLERANCE = 1e-4   # 相对Frobenius重建残差收敛阈值；实际迭代次数逐图记录。
COMPARISON_RPCA_MAX_ITERATIONS = 200
COMPARISON_CLAHE_CLIP = 2.0
COMPARISON_CLAHE_GRID = (8, 8)
COMPARISON_UNSHARP_SIGMA = 8.0 # 分析网格，约原始32像素；掩膜归一化高斯背景。
COMPARISON_UNSHARP_GAIN = .8   # 常规带符号反锐化，不采用本文候选或门控。
COMPARISON_DEPTH_QUANTILE = .995 # 每组训练有效深度绝对值的分位数，量程在验证/测试时固定。
COMPARISON_PREDICTION_FLOOR = .001 # PR/AP保留低分框；最终工作阈值仍只由验证集选定。
COMPARISON_PREP_WORKERS = 5    # 并行预处理图数；临时浮点缓存不压缩以减少CPU等待。
# 扩展主流预处理对比：--paper-expanded-comparison；每类两档参数，只用验证AP50选档。
EXPANDED_COMPARISON_SOURCE = (PROJECT_ROOT/'outputs'/'step10_论文实验'/'实验一'/'预处理对比与YOLO'
                              /'20261203_134657')
EXPANDED_COMPARISON_PARAMETERS = {
    'gaussian': ({'sigma':.8}, {'sigma':1.6}),
    'bilateral': ({'diameter':7,'sigma_color_noise':2.,'sigma_space':2.},
                  {'diameter':11,'sigma_color_noise':4.,'sigma_space':3.}),
    'guided': ({'radius':3,'epsilon_noise_squared':1.},
               {'radius':7,'epsilon_noise_squared':4.}),
    'nlm': ({'h':3.,'template_window':7,'search_window':15},
            {'h':7.,'template_window':7,'search_window':21}),
    'wavelet': ({'wavelet':'db2','level':2,'threshold_multiplier':.5},
                {'wavelet':'db2','level':3,'threshold_multiplier':1.}),
    'savgol': ({'window':15,'order':2}, {'window':61,'order':2}),
    'polynomial': ({'degree':3}, {'degree':7}),
    'tophat': ({'diameter':65}, {'diameter':129}),
}
EXPANDED_METHOD_LABELS = {
    'gaussian':'Gaussian filtering','bilateral':'Bilateral filtering','guided':'Guided filtering',
    'nlm':'Non-local means','wavelet':'Wavelet shrinkage','savgol':'Savitzky-Golay compensation',
    'polynomial':'Polynomial detrending','tophat':'Morphological white top-hat',
}
# 已训练16方法的验证/测试/训练/全库分层复核，命令行--paper-comparison-census。
COMPARISON_CENSUS_SOURCE = (PROJECT_ROOT/'outputs'/'step10_论文实验'/'实验一'/'主流预处理扩展对比'
                            /'20261203_153015')
COMPARISON_OVERALL_SOURCE = (COMPARISON_CENSUS_SOURCE/'验证测试全库分层复核'/'20261203_164322')
COMPARISON_OVERALL_METHODS = ('raw','median','pca','rpca','gaussian','bilateral','guided','tophat','full')
# 框架图候选实测示例：--paper-framework-examples，按图像高干扰与实例低隆起标签筛选。
FRAMEWORK_EXAMPLE_COLORMAP = 'turbo' # 所有空间强度图使用相同色板，缺测为浅灰。
FRAMEWORK_EXAMPLE_QUANTILES = (1.,99.) # 仅展示裁切色阶，数值计算不截断。
FRAMEWORK_EXAMPLE_MODEL = (PROJECT_ROOT/'outputs'/'step10_论文实验'/'实验一'/'全纹理分层分析'
                           /'20261119_135855'/'全纹理增强门控模型.joblib')
FRAMEWORK_EXAMPLE_OUTPUT = (PROJECT_ROOT/'outputs'/'step10_论文实验'/'实验一'/'论文方法框架'
                            /'高干扰低隆起_同源示例')
COMPARISON_RUN_DIR = None      # compare模式：None自动选择OUTPUT_ROOT中最新的已完成research目录。
# 先前已明确不纳入研究的贯穿气泡；仅内存排除，不删除原图或修改标注/既有划分。
EXCLUDED_DEPTH_NAMES = ('R-20260119_12_39_42_184_4.tif',)
DEPTH_PATH = PROJECT_ROOT / 'data' / '深度图' / 'R-20261020_11_11_43_797_5.tif'
DEPTH_SEARCH_RECURSIVE = True  # 文件夹是否包括子目录；按文件名顺序处理TIFF。
NORMAL_PATH = None            # 单张可指定法向图；文件夹模式须None，按完整深度文件名+'_normal.png'匹配。
NORMAL_SEARCH_ROOT = PROJECT_ROOT / 'data' / '法向量图'
OUTPUT_ROOT = PROJECT_ROOT / 'outputs' / 'step10_论文实验' / '实验一' / '补偿检测'
MODEL_PATH = None             # predict时None自动找本输出根目录最新模型；只加载自己生成的可信joblib。
OPERATING_MODE = '检出优先'    # 可选：'低误报'、'检出优先'。两者是权衡，不是第二档处处更好。
DETECTION_THRESHOLD_OVERRIDE = None  # predict时可指定0—1候选评分阈值；None沿用验证集值，调低增加报警。

# 图像行y是连续扫描序号，列x是胎宽位置；深度单位未知，不能直接称毫米。
INVALID_VALUES = ()            # 额外无效值，如(-9999,)；NaN/Inf始终无效，0默认有效。
POSITIVE_DEPTH_IS_BULGE = True # True表示深度值增大为凸起；False只反转分析残差，补偿深度仍保留原始方向。
STRIDE = 4                    # 4×4块中位数分析网格；不改原图。约10像素缺陷需用更细网格重新训练验证。
MIN_BLOCK_VALID_FRACTION = .75 # 一个分析块至少75%原始点有效，否则缺测。
MIN_COLUMN_VALID_FRACTION = .90 # 共同变化参照列在整图中的有效比例。
REFERENCE_EDGE_TRIM_FRACTION = .08 # 对高支持列范围两侧各去掉8%，仅影响运动参照，不直接裁掉检测边缘。
MIN_STABLE_COLUMNS = 30        # 共同变化至少需要的稳定分析列数量。
MIN_COMMON_PAIR_POINTS = 20    # 每一对轮廓差分至少需多少个共同有效分析列。
MOTION_LAGS = (1, 4, 16, 64, 256) # 分析网格行间隔，默认对应原图4/16/64/256/1024行；多间距约束抑制积分漂移。
MOTION_NOISE_FLOOR = .30       # 原始深度单位；差分MAD权重的下限，防止少数极低噪声约束权重无限大。
USE_AFFINE_COMMON = False      # 当前图方法仅补偿逐行共同平移；True明确报错，不偷偷输出未实现的横向运动。

# 每个(sigma_y,sigma_x)以分析网格为单位，默认分别覆盖圆、瘦长及较大凸起。
# 不要求外形严格椭圆；尺度更大更关注宽缓变化，但可能与正常结构混淆。修改须重训模型。
SCALES = ((4,4), (8,8), (16,8), (8,24), (16,24), (32,16), (32,48), (64,32))
SCORE_NOISE_FLOOR = .25         # 原始深度单位；局部统计噪声分母下限，防止弱背景被无限放大。
STRUCTURED_NOISE_WEIGHT = .18   # 较慢背景起伏进入分母的权重；增大更抗条纹/结构噪声，也可能漏宽缓气泡。
STRUCTURED_NOISE_FLOOR = .20    # 结构噪声分母的加性下限，原始深度单位。
MIN_LOCAL_SUPPORT = .85        # 每个尺度局部窗口至少有效比例；参考不足不强行外推。
EDGE_MIN_DISTANCE = 4          # 分析格点，到缺测/图边的距离不足此值不作可靠候选；默认约16原始像素。
EDGE_RELIABLE_DISTANCE = 20    # 分析格点，默认约80原始像素；距离越小连续降低分数，避免右侧噪声假凸起。
PROPOSAL_THRESHOLD = 2.8       # 无量纲种子分数；只是高召回候选入口，不是最终缺陷判定。
PROPOSAL_LOW_RATIO = .55       # 候选扩展分数为种子门槛×此值；过低容易连上正常纹理。
MIN_PROPOSAL_AMPLITUDE = .50   # 原始深度单位；最小多尺度局部对比，而非真实凸起高度。
MIN_PROPOSAL_AREA = 8          # 分析网格点数；默认相当于128原始像素面积。
MIN_PROPOSAL_EXTENT_PIXELS = 12 # 候选宽和高的最小原始像素跨度；不等于对10像素缺陷已验证。
PEAK_SEPARATION_CELLS = 17     # 寻找局部峰的窗口宽度，单位分析格点；过大会合并邻近气泡。
PEAK_SUPPORT_SIGMAS = 2.5      # 单个峰的最大支撑半径/sigma，避免贯穿纹理将候选无限连接。

# 仅验证集用于阈值选择；训练集拟合候选模型，测试集不调参。正常报警≠绝对物理误报真值。
RANDOM_SEED = 20261116
TREE_COUNT = 400              # 候选评分树数量；更多更稳定但训练/预测较慢。
TREE_MAX_DEPTH = 10           # 树深上限；更深可能记住小数据集。
TREE_MIN_LEAF = 2             # 每叶最少候选数；增大更保守、更平滑。
MATCH_IOU = .10                # 宽松实例匹配主指标，另报告.30/.50；不可把.10当高精度定位。
NORMAL_ALERT_BUDGET_CONSERVATIVE = .25 # 低误报档：验证集正常图平均报警上限。
NORMAL_ALERT_BUDGET_BALANCED = 1.0     # 检出优先档：验证集正常图平均报警上限。

# 增强比检测更保守。未增强的区域仍完整保留在原始/补偿深度，不能只用增强图训练下游网络。
ENHANCEMENT_MIN_CONFIDENCE = .60 # 候选模型分数，并非校准后的真实概率；低可信候选不增强。
ENHANCEMENT_GAIN = .80          # 证据增益系数，0关闭增强。
ENHANCEMENT_MAX_INCREMENT = 2.0 # 原始深度单位；每点最大增加量，防止误报被过度强化。
PREVIEW_SIZE = (1100, 1600)     # 只缩略派生报告预览，原始data不改。
EXPORT_DETAIL_SPLITS = ('validation', 'test') # research导出这些集合的图像、曲线和逐候选CSV；train仍有统计。
SAVE_FULL_RESOLUTION_OVERLAY = False # True另存原分辨率法向候选框PNG，较占空间。
SAVE_DERIVED_DEPTH_TIFF = False # True另存原分辨率补偿/增强float32 TIFF；增强TIFF不能测真实缺陷高度。
USE_TEMP_CACHE = True          # 可重算特征缓存仅在系统temp；输入文件或核心参数变化自动失效。
SYNTHETIC_NORMAL_IMAGES = 6    # 正常验证图已知位移+凸起注入检查数量；只作受控诊断。
# =============================================================

# 前置模式识别：analysis运行“共同/气泡/噪声模式→方法设计”；mechanism保留旧可辨识诊断。
ANALYSIS_BANDS = 24               # 高支持胎宽区域划为24带，奇偶带互为不重叠参照；并非统计独立传感器。
ANALYSIS_SPLITS = ('train','validation')
ANALYSIS_LAGS = (1,4,16,64,256) # 4×4分析格点，多间距对比；不强行对齐不同图相位。
ANALYSIS_NULL_SHIFTS = 20        # 留出带轨迹循环平移负对照次数。
ANALYSIS_BOOTSTRAPS = 1000       # 按图重采样置信区间，不把同图多个缺陷当独立样本。
ANALYSIS_NORMAL_INJECTIONS = 6   # 仅正常训练图受控注入。
ANALYSIS_SEED = 20261117
ANALYSIS_OUTPUT = PROJECT_ROOT/'outputs'/'step10_论文实验'/'实验一'/'前置模式分析'
PATTERN_OUTPUT = PROJECT_ROOT/'outputs'/'step10_论文实验'/'实验一'/'前置模式识别'
PATTERN_SCALES = ((4,4),(8,8),(16,8),(8,24),(16,24),(32,16),(32,48),(64,32)) # (行σ,列σ)，分析格点；与补偿实验尺度族相对应。
PATTERN_COMMON_LAG = 16        # 共同模式差分间距，默认64原始行；不依赖补偿结果。
PATTERN_MIN_RESPONSE = .25     # 原始深度单位；正尺度计数至少超过此值且超过该区域最大响应一半。
PATTERN_NOISE_FLOOR = .25      # 原始深度单位；差异/噪声比的分母下限，非检出阈值。
PATTERN_MIN_SIDE_VALID = .60   # 同行左右参照至少60%有效，才进入局部高差配对主统计。
PATTERN_MIN_ROI_VALID = .70    # 诊断框至少70%有效；低支持气泡仍保留并注明参考不足。
PATTERN_EDGE_WIDTH_PX = 160   # 正常边缘困难对照的搜索带，距缺测/图边的原始像素距离。
PATTERN_EDGE_BOX_PX = 128     # 边缘高响应点周围的诊断框大小；不属于人工气泡标签。
PATTERN_INVARIANCE_IMAGES = 6 # 固定前6张图核验行常数扰动抵消，不按结果挑选。
PATTERN_MAX_EXAMPLES = 8     # 按形态中位例、弱例、边缘例等公开规则生成可视化。
PATTERN_SEED = 20261117       # 正常区域随机行位置的固定种子；不按响应选配对背景。
POSITION_MIN_PREDICTED_AREA_OVERLAP = .50 # 位置命中补充口径：预测中心在GT内且预测面积至少此比例落在GT内。

# 全纹理正式实验：仅4.1—4.4，不运行后续深度学习对比和完整消融。
PAPER_OUTPUT = PROJECT_ROOT/'outputs'/'step10_论文实验'/'实验一'/'全纹理分层分析'
PAPER_RESUME_DIR = None       # 已有正式输出目录可填Path；缓存仍在系统临时目录。
PAPER_RENDER_SOURCE = PROJECT_ROOT/'outputs'/'step10_论文实验'/'实验一'/'全纹理分层分析'/'20261119_135855'
PAPER_RENDER_OUTPUT = PAPER_RENDER_SOURCE/'英文图表修订'
PAPER_ONLY_FIGURES = None     # None=全部10张（2—11）；(4,8,9)只重绘这些图；1仅刷新数据表，不画数量图。
PAPER_DPI = 1000              # 正式PNG采用1000dpi，超过900dpi要求；同时输出矢量PDF，预览仅存临时目录。
PAPER_VERSION = 'full_v1'
PAPER_SEED = 20261119
PAPER_MORPHOLOGIES = ('oval','broad_shallow','irregular','pointed')
PAPER_MORPHOLOGY_LABELS = {'oval':'Elliptical','broad_shallow':'Low-relief','irregular':'Irregular','pointed':'Sharp-peaked'}
PAPER_CONTEXT_EXPAND_PX = 100
PAPER_TRACE_MAX_MISMATCH = .15 # 仅自动选例时：8条显示带相对共同轨迹的RMS失配上限。
PAPER_TRACE_EXAMPLES = {      # 图3按指定文件展示；None恢复自动选例。这里只指定展示等级，不改原始标注。
    'low':'R-20261008_17_27_34_284_2.tif',
    'medium':'R-20260921_10_37_07_020_2.tif',
    'high':'R-20260923_12_55_06_218_2.tif',
}
# 图9用户从预览中选定的实例。文件名与instance_id共同校验，避免同图多个气泡选错。
# None恢复旧自动最大增益选例；此处只影响论文示例，不改变标注或全库统计。
PAPER_FIG09_EXAMPLES = {
    'oval':{'name':'R-20261014_09_27_40_418_1.tif','instance_id':'b_ca44d03d2a08','preview_id':'E064'},
    'broad_shallow':{'name':'R-20261010_16_27_06_212_3.tif','instance_id':'b_bb0967b784fb','preview_id':'E139'},
    'irregular':{'name':'R-20260923_15_07_30_470_4.tif','instance_id':'b_a6fdc3463e5b','preview_id':'E173'},
    'pointed':{'name':'R-20260923_12_55_09_533_4.tif','instance_id':'b_ae2067042eb9','preview_id':'E193'},
}
PAPER_DISPLAY_QUANTILES = (2., 98.) # 图4/9色轴参考各裁图的稳健分位数，防止少量边缘极值压缩色阶；仅影响显示。
PAPER_DISPLAY_ROI_QUANTILES = (.5, 99.5) # 同时覆盖框内此范围，避免小面积缺陷因全图分位截断而被大面积饱和。
# 图4/9均采用每例独立的局部范围与等间隔刻度（白色是显示范围中点，不固定为0）；图9每行前三图共享色轴。
# 分位范围外仅颜色饱和，原始值、剖面和统计不改；实际色限与饱和比例写入Fig04/09_color_limits.json。
PAPER_COMMON_LAGS = (1,4,16,64,256) # 分析网格行间距；不是不同图波形对齐。
PAPER_ENHANCEMENT_MODEL = '检出优先'
PAPER_GAIN_SWEEP = (.2,.4,.8,1.2,1.6) # 固定扫描，不在测试集选择最佳增益。
PAPER_INCREMENT_EPS = .05     # 原始深度单位；统计得到实际增强的区域比例。
PAPER_INJECTION_WIDTHS = (.10,.25,.45,.65) # 有效胎宽的FWHM比例；大宽度专门检查失效边界。
PAPER_INJECTION_NORMALS_PER_TEXTURE = 2 # 每种实际存在的正常纹理取前2张验证图；空目录不冒充有数据。
PAPER_BOOTSTRAPS = 1000       # 同图实例先聚合；置信区间按母图重采样。

def compensate(z,affine=False):
    if affine:raise NotImplementedError('当前只实现径向共同平移代理，不实现横向梯度补偿')
    h,w=z.shape
    col=np.mean(np.isfinite(z),axis=0)>MIN_COLUMN_VALID_FRACTION;ids=np.flatnonzero(col)
    if len(ids)<MIN_STABLE_COLUMNS:raise ValueError('too few stable columns')
    trim=max(1,int(len(ids)*REFERENCE_EDGE_TRIM_FRACTION));col[:ids[trim]]=False;col[ids[-trim]:]=False
    vv=z[:,col];rr=[];cc=[];bb=[];ww=[]
    for lag in MOTION_LAGS:
        if lag>=h:continue
        delta=vv[lag:]-vv[:-lag];count=np.isfinite(delta).sum(1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            d=np.nanmedian(delta,axis=1);mad=1.4826*np.nanmedian(np.abs(delta-d[:,None]),axis=1)
        ok=np.isfinite(d)&(count>=MIN_COMMON_PAIR_POINTS);y=np.flatnonzero(ok)
        rr.extend(y.tolist());cc.extend((y+lag).tolist());bb.extend(d[y].tolist());ww.extend((1/np.maximum(mad[y],MOTION_NOISE_FLOOR)**2).tolist())
    rr=np.array(rr);cc=np.array(cc);b=np.array(bb);wt=np.array(ww)
    adjacency=coo_matrix((np.ones(len(rr)*2),(np.r_[rr,cc],np.r_[cc,rr])),shape=(h,h)).tocsr()
    nc,labels=connected_components(adjacency,directed=False)
    main=np.argmax(np.bincount(labels));nodes=np.flatnonzero(labels==main);lookup=np.full(h,-1);lookup[nodes]=np.arange(len(nodes))
    keep=(lookup[rr]>=0)&(lookup[cc]>=0);r=lookup[rr[keep]];c=lookup[cc[keep]];b=b[keep];wt=wt[keep]
    n=len(nodes);e=np.arange(len(r));A=coo_matrix((np.r_[-np.ones(len(r)),np.ones(len(r))],(np.r_[e,e],np.r_[r,c])),shape=(len(r),n)).tocsr()
    # 只固定一个高度零点。它不影响位移的起伏和相同图内的局部高差。
    anchor=coo_matrix(([max(wt.sum(),1.)],([0],[0])),shape=(n,n)).tocsr()
    solution=spsolve(A.T@diags(wt)@A+anchor,A.T@(wt*b))
    a=np.full(h,np.nan,dtype='f');a[nodes]=(solution-np.median(solution)).astype('f')
    compensated=z-a[:,None]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        static=np.nanmedian(compensated,axis=0)
    residual=compensated-static
    return residual,static,a,np.zeros(h,dtype='f'),z-static


def smooth(z,sy,sx):
    def filt(a):
        for _ in range(3):
            a=uniform_filter(a,size=(max(1,int(round(np.sqrt(4*sy*sy+1)))//2*2+1),max(1,int(round(np.sqrt(4*sx*sx+1)))//2*2+1)),mode='nearest')
        return a
    ok=np.isfinite(z);w=filt(ok.astype('f'))
    a=filt(np.where(ok,z,0).astype('f'))
    return np.divide(a,w,out=np.full_like(a,np.nan),where=w>.2)


def read(path):
    a=tifffile.imread(path).astype('f')
    if a.ndim!=2:raise ValueError('深度图必须为单通道二维原始TIFF')
    a[~np.isfinite(a)]=np.nan
    for value in INVALID_VALUES:a[a==value]=np.nan
    h,w=a.shape
    ph=(-h)%STRIDE;pw=(-w)%STRIDE
    if ph or pw:a=np.pad(a,((0,ph),(0,pw)),constant_values=np.nan)
    v=a.reshape(a.shape[0]//STRIDE,STRIDE,a.shape[1]//STRIDE,STRIDE)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        b=np.nanmedian(v,axis=(1,3));s=np.mean(np.isfinite(v),axis=(1,3));b[s<MIN_BLOCK_VALID_FRACTION]=np.nan
    return b,(h,w)


def features(z,affine=False,comp=True,*,ablation=None):
    if ablation=='no_motion':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            static=np.nanmedian(z,axis=0)
        residual=z-static
        a=np.where(np.isfinite(z).any(axis=1),0.,np.nan).astype('f')
        slope=np.zeros(len(z),'f')
    else:
        residual,static,a,slope,r=compensate(z,affine)
        if not comp:residual=r
    if not POSITIVE_DEPTH_IS_BULGE:residual=-residual
    valid=np.isfinite(residual)
    dist=distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]
    # 局部高频噪声与较慢噪声；不使用标注信息。
    hf=residual-smooth(residual,1,1)
    local=1.4826*smooth(np.abs(hf),12,6)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        colnoise=np.nanmedian(local,axis=0)
    local=np.maximum(local,colnoise[None,:]*.5)
    best=np.zeros(z.shape,'f');bestamp=np.zeros_like(best);bestscale=np.zeros(z.shape,'u1');second=np.zeros_like(best);stack=[]
    for k,(sy,sx) in enumerate(SCALES):
        if ablation=='basic_evidence' and (sy,sx)!=ABLATION_REFERENCE_SCALE:continue
        inner=smooth(residual,sy,sx)
        dx=inner-smooth(residual,sy,sx*3)
        if ablation=='basic_evidence':
            amp=dx*1.8
        else:
            dy=inner-smooth(residual,sy*3,sx)
            amp=np.minimum(dy,dx)*1.8
        if ablation=='no_reliability':
            score=np.where(valid,np.maximum(amp,0)/SCORE_NOISE_FLOOR,0)
            second=np.maximum(second,np.minimum(best,score))
            choose=score>best;best[choose]=score[choose];bestamp[choose]=amp[choose];bestscale[choose]=k
            continue
        noise=np.maximum(SCORE_NOISE_FLOOR,local/np.sqrt(min(sy*sx,36)))
        # 加入未平均掉的较慢局部起伏，避免高频小却存在结构噪声时分数虚高。
        scalevar=smooth(np.abs(residual-smooth(residual,sy*3,sx*3)),sy*2,sx*2)
        den=np.maximum(noise,STRUCTURED_NOISE_WEIGHT*scalevar+STRUCTURED_NOISE_FLOOR)
        score=np.maximum(amp,0)/den
        support=uniform_filter(valid.astype('f'),size=(max(3,int(2*sy+1)),max(3,int(2*sx+1))),mode='constant')
        score[(support<MIN_LOCAL_SUPPORT)|(~valid)|(dist<EDGE_MIN_DISTANCE)]=0
        # 低可信边缘不是直接删掉，而是增加门槛。
        score*=np.minimum(1,dist/EDGE_RELIABLE_DISTANCE)
        stack.append(score)
        second=np.maximum(second,np.minimum(best,score))
        choose=score>best;best[choose]=score[choose];bestamp[choose]=amp[choose];bestscale[choose]=k
    return {'score':best,'amplitude':bestamp,'scale':bestscale,'valid':valid,'residual':residual,'static':static,'common':a,'slope':slope,'noise':local,'distance':dist,'second':second}


FEATURE_NAMES=['log_height','log_width','log_area','fill','aspect','score_max','score_mean','score_p90','amp_max','amp_mean','amp_p90','noise_mean','noise_p90','distance_min','distance_mean','peak_distance','scale_mean','second_ratio','residual_std','residual_range','positive_fraction','horizontal_contrast','vertical_contrast','core_vs_ring','static_range','x_position','y_boundary','column_coherence','row_coherence']


def finite_med(a):
    a=np.asarray(a);a=a[np.isfinite(a)];return float(np.median(a)) if a.size else 0.


def region_features(feat,pred,labs):
    rows=[];r=feat['residual'];h,w=r.shape
    for p in pred:
        x0,y0,x1,y1=[v//STRIDE for v in p['bbox']];box=np.s_[y0:y1,x0:x1];m=labs[box]==p['component'];rh,rw=m.shape
        def stats(key):
            a=feat[key][box][m];a=a[np.isfinite(a)];return [float(np.max(a)),float(np.mean(a)),float(np.quantile(a,.90))] if a.size else [0.,0.,0.]
        sm=stats('score');am=stats('amplitude');nm=stats('noise');dm=stats('distance')
        py,px=p['peak'][1]//STRIDE,p['peak'][0]//STRIDE
        sub=r[box];rr=sub[m];rr=rr[np.isfinite(rr)];center=finite_med(rr)
        left=r[y0:y1,max(0,x0-rw):x0];right=r[y0:y1,x1:min(w,x1+rw)]
        top=r[max(0,y0-rh):y0,x0:x1];bottom=r[y1:min(h,y1+rh),x0:x1]
        contrast_x=center-finite_med(np.r_[left.ravel(),right.ravel()]);contrast_y=center-finite_med(np.r_[top.ravel(),bottom.ravel()])
        xa,xb=max(0,x0-rw//2),min(w,x1+rw//2);ya,yb=max(0,y0-rh//2),min(h,y1+rh//2)
        ring=r[ya:yb,xa:xb].copy();ring[y0-ya:y1-ya,x0-xa:x1-xa]=np.nan
        st=feat['static'][x0:x1];st=st[np.isfinite(st)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            c=np.nanmedian(sub,axis=1);d=np.nanmedian(sub,axis=0)
        def coherence(a,v,axis):
            av=np.nan_to_num(a);vv=np.nan_to_num(v);centered=av-np.mean(av,axis=axis,keepdims=True);v=vv-vv.mean()
            dots=(centered*v[:,None]).sum(0) if axis==0 else (centered*v[None,:]).sum(1)
            norms=np.linalg.norm(centered,axis=axis)*np.linalg.norm(v)
            return float(np.median(np.divide(dots,norms,out=np.zeros_like(dots),where=norms>1e-8)))
        vals=[np.log1p(rh*STRIDE),np.log1p(rw*STRIDE),np.log1p(p['area']),m.mean(),np.log((rw+.1)/(rh+.1)),*sm,*am,nm[1],nm[2],float(feat['distance'][box][m].min()),dm[1],float(feat['distance'][py,px]),float(feat['scale'][box][m].mean()),float(feat['second'][py,px]/max(feat['score'][py,px],1e-5)),float(np.std(rr)) if rr.size else 0.,float(np.ptp(rr)) if rr.size else 0.,float(np.mean(rr>0)) if rr.size else 0.,contrast_x,contrast_y,center-finite_med(ring),float(np.ptp(st)) if st.size else 0.,px/w,min(py,h-py)/h,coherence(sub,c,0),coherence(sub,d,1)]
        assert len(vals)==len(FEATURE_NAMES)
        rows.append(np.nan_to_num(vals,nan=0,posinf=0,neginf=0).tolist())
    return rows


def detect_split(feat,threshold=2.8,low=.55,minarea=8):
    score=feat['score'];soft=gaussian_filter(score,1)
    maxima=(soft>=maximum_filter(soft,size=PEAK_SEPARATION_CELLS,mode='constant'))&(score>=threshold)
    markers,n=label(maxima)
    if not n:return [],np.zeros(score.shape,'i')
    mask=(score>=threshold*low)&(feat['amplitude']>=MIN_PROPOSAL_AMPLITUDE)
    terrain=np.clip(254*(1-score/max(float(score.max()),1e-6)),0,254).astype('u1');terrain[~mask]=255
    labs=watershed_ift(terrain,markers.astype('i'));labs[~mask]=0
    objs=find_objects(labs);out=[]
    for idx,box in enumerate(objs,1):
        if box is None:continue
        sub=labs[box]==idx;vals=score[box][sub]
        if vals.size<minarea or vals.max()<threshold:continue
        pos=np.argmax(np.where(sub,score[box],-1));yy,xx=np.unravel_index(pos,sub.shape);yy+=box[0].start;xx+=box[1].start
        sy,sx=SCALES[int(feat['scale'][yy,xx])]
        # 单个候选的支撑由响应尺度约束，避免贯穿纹理把整片背景连接起来。
        y0=max(box[0].start,yy-int(PEAK_SUPPORT_SIGMAS*sy));y1=min(box[0].stop,yy+int(PEAK_SUPPORT_SIGMAS*sy)+1)
        x0=max(box[1].start,xx-int(PEAK_SUPPORT_SIGMAS*sx));x1=min(box[1].stop,xx+int(PEAK_SUPPORT_SIGMAS*sx)+1)
        clipped=labs[y0:y1,x0:x1]==idx
        if clipped.sum()<minarea:continue
        ys,xs=np.where(clipped);y0a,y1a=y0+ys.min(),y0+ys.max()+1;x0a,x1a=x0+xs.min(),x0+xs.max()+1
        if min(y1a-y0a,x1a-x0a)*STRIDE<MIN_PROPOSAL_EXTENT_PIXELS:continue
        out.append({'bbox':[int(x0a*STRIDE),int(y0a*STRIDE),int(x1a*STRIDE),int(y1a*STRIDE)],'peak':[int(xx*STRIDE+STRIDE//2),int(yy*STRIDE+STRIDE//2)],'score':float(score[yy,xx]),'area':int(clipped.sum()*STRIDE**2),'component':idx})
    return out,labs


def overlaps(p,gt):
    b=p['bbox'];ans=[]
    for i in gt:
        a=json.loads(i['bbox_xyxy']);ar=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-ar;ans.append(ar/max(1,union))
    return max(ans,default=0.)


def training(rows):
    xx=[];yy=[];ww=[]
    for r in rows:
        if r['split']!='train':continue
        labels=[];features0=[]
        for p,vec in zip(r['predictions'],r['vectors']):
            ov=overlaps(p,r['instances'])
            if r['kind']=='normal':y=0
            elif ov>=.1:y=1
            else:continue
            labels.append(y);features0.append(vec)
        for y,v in zip(labels,features0):xx.append(v);yy.append(y);ww.append(1/max(1,len(labels)))
    yy=np.array(yy);ww=np.array(ww)
    for c in [0,1]:ww[yy==c]*=.5/max(ww[yy==c].sum(),1e-9)
    return np.array(xx),yy,ww*len(yy)


def load_research_records():
    """读取当前标注和原图级固定划分，不借用旧PCA数值报告的数据快照。"""
    import importlib.util
    path=PROJECT_ROOT/'实验步骤'/'step02_正常基准与PCA稳定模式.py'
    spec=importlib.util.spec_from_file_location('tire_inventory_loader',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    records,_,fingerprint=module.load_records()
    records=[r for r in records if Path(r['depth_path']).name not in EXCLUDED_DEPTH_NAMES]
    # 模型建议边界尚未精修，只保留存在性标签；新训练纳入前须人工确认边界。
    for row in records:
        row['instances']=[i for i in row['instances'] if '框边界取双支模型候选' not in i.get('notes','')]
    if len({r['sample_id'] for r in records})!=len(records):raise ValueError('重复sample_id')
    return records,fingerprint


def write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else ['sample_id'])
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def evaluate_rows(rows, score_lists, threshold, iou_threshold=.1):
    """IoU一对一匹配；缺陷图未匹配候选只列待查，不假定人工标注穷尽所有缺陷。"""
    totals = {'defect_images': 0, 'instances': 0, 'matched': 0, 'unmatched_on_defect': 0,
              'normal_images': 0, 'normal_alerts': 0, 'normal_images_with_alert': 0}
    details = []
    for row, scores in zip(rows, score_lists):
        predictions = [{**p, 'confidence': float(s)} for p, s in zip(row['predictions'], scores) if s >= threshold]
        gt = row['instances']
        pairs = match_iou(predictions, gt, iou_threshold)
        if row['kind'] == 'normal':
            totals['normal_images'] += 1
            totals['normal_alerts'] += len(predictions)
            totals['normal_images_with_alert'] += bool(predictions)
        else:
            totals['defect_images'] += 1
            totals['instances'] += len(gt)
            totals['matched'] += len(pairs)
            totals['unmatched_on_defect'] += len(predictions) - len(pairs)
        details.append({'sample_id': row['sample_id'], 'name': Path(row['depth_path']).name,
                        'split': row['split'], 'kind': row['kind'], 'depth_path': row['depth_path'],
                        'normal_path': row['normal_path'], 'instances': len(gt), 'matched': len(pairs),
                        'predictions': len(predictions), 'pairs': pairs})
    totals['recall'] = totals['matched'] / totals['instances'] if totals['instances'] else None
    totals['normal_alerts_per_image'] = totals['normal_alerts'] / totals['normal_images'] if totals['normal_images'] else None
    totals['normal_image_alert_rate'] = totals['normal_images_with_alert'] / totals['normal_images'] if totals['normal_images'] else None
    return totals, details


def match_iou(predictions, instances, threshold):
    from scipy.optimize import linear_sum_assignment
    if not predictions or not instances:
        return []
    overlaps0 = np.array([[overlaps(p, [inst]) for p in predictions] for inst in instances])
    # 先最大化达到门槛的匹配数量，再按IoU择优，避免总IoU最优却牺牲可用匹配。
    weights = (overlaps0 >= threshold).astype(float) * (min(overlaps0.shape) + 1) + overlaps0
    ii, jj = linear_sum_assignment(-weights)
    return [{'gt_index': int(i), 'prediction_index': int(j), 'iou': float(overlaps0[i, j])}
            for i, j in zip(ii, jj) if overlaps0[i, j] >= threshold]


def match_position(predictions, instances):
    """位置发现的补充指标，一对一；与IoU精确定位及报警阈值分别报告。"""
    from scipy.optimize import linear_sum_assignment
    if not predictions or not instances:return []
    eligible=np.zeros((len(instances),len(predictions)),bool);quality=np.zeros_like(eligible,dtype=float)
    for i,gt in enumerate(instances):
        b=json.loads(gt['bbox_xyxy']) if isinstance(gt['bbox_xyxy'],str) else gt['bbox_xyxy']
        for j,p in enumerate(predictions):
            a=p['bbox'];cx=(a[0]+a[2])/2;cy=(a[1]+a[3])/2
            intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            area=max((a[2]-a[0])*(a[3]-a[1]),1e-8)
            eligible[i,j]=(b[0]<=cx<b[2] and b[1]<=cy<b[3] and intersection/area>=POSITION_MIN_PREDICTED_AREA_OVERLAP)
            quality[i,j]=intersection/area
    ii,jj=linear_sum_assignment(-(eligible*(min(eligible.shape)+1)+quality))
    return [{'gt_index':int(i),'prediction_index':int(j),'prediction_area_inside_gt':float(quality[i,j])} for i,j in zip(ii,jj) if eligible[i,j]]


def score_rows(rows, model):
    results = []
    for row in rows:
        if not row['vectors']:
            results.append([])
            continue
        x = np.asarray(row['vectors'])
        if isinstance(model, dict):
            w = model['hist_weight']
            scores = w * model['hist'].predict_proba(x)[:, 1] + (1 - w) * model['extra'].predict_proba(x)[:, 1]
        else:
            scores = model.predict_proba(x)[:, 1]
        results.append(scores.tolist())
    return results


def select_threshold(rows, score_lists, thresholds, budget):
    curve = []
    for threshold in thresholds:
        metrics, _ = evaluate_rows(rows, score_lists, float(threshold), MATCH_IOU)
        curve.append({'threshold': float(threshold), **metrics})
    feasible = [r for r in curve if r['normal_alerts_per_image'] is not None and r['normal_alerts_per_image'] <= budget]
    if not feasible:
        raise ValueError('当前候选评分在给定阈值范围内无法达到正常图报警预算。')
    best = max(feasible, key=lambda r: (r['recall'], -r['unmatched_on_defect'], -r['normal_alerts_per_image'], r['threshold']))
    return best, curve


def enhancement_maps(feat, predictions, scores, threshold, *, boundary_weight=True):
    """只加受限、平滑的正向证据；不把增强图当几何测量真值。"""
    score_map = np.zeros(feat['score'].shape, dtype=np.float32)
    for p, confidence in zip(predictions, scores):
        if confidence < max(threshold, ENHANCEMENT_MIN_CONFIDENCE):
            continue
        x0, y0, x1, y1 = [v // STRIDE for v in p['bbox']]
        score_map[y0:y1, x0:x1] = np.maximum(score_map[y0:y1, x0:x1], confidence)
    reliability = np.clip(feat['distance'] / EDGE_RELIABLE_DISTANCE, 0, 1) if boundary_weight else 1.
    positive_evidence = np.maximum(feat['amplitude'], 0)
    gate = gaussian_filter(score_map, 1) * reliability
    # 分数较低的背景不因为位于矩形框内而得到同样增强。
    gate *= np.clip((feat['score'] - PROPOSAL_THRESHOLD * PROPOSAL_LOW_RATIO) / max(PROPOSAL_THRESHOLD, 1e-6), 0, 1)
    increment = np.minimum(ENHANCEMENT_GAIN * gate * positive_evidence, ENHANCEMENT_MAX_INCREMENT)
    increment[~np.isfinite(feat['residual'])] = 0
    return gate, increment


def array_preview(values, symmetric=True, limit=None):
    valid = np.isfinite(values)
    if symmetric:
        bound = limit or (float(np.quantile(np.abs(values[valid]), .98)) if valid.any() else 1.)
        bound = max(bound, .01)
        scaled = np.clip(values / bound, -1, 1)
        rgb = np.stack([np.where(scaled >= 0, 255, 255 * (1 + scaled)),
                        255 * (1 - np.abs(scaled)), np.where(scaled <= 0, 255, 255 * (1 - scaled))], axis=-1)
    else:
        bound = max(limit or 1., .01)
        scaled = np.clip(values / bound, 0, 1)
        rgb = np.stack([255 * scaled, 180 * scaled, 255 * (1 - scaled)], axis=-1)
    rgb = np.nan_to_num(rgb).astype(np.uint8)
    rgb[~valid] = 0
    return Image.fromarray(rgb)


def export_case(row, feat, scores, threshold, outdir):
    """法向只用于展示；所有检测输入来自原始深度。"""
    case_dir = outdir / '逐图结果' / row['sample_id']
    case_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(row['normal_path']) as image:
        original_size = image.size
        preview = image.convert('RGB')
    if SAVE_FULL_RESOLUTION_OVERLAY:
        full = preview.copy()
        full_draw = ImageDraw.Draw(full)
        for p, s in zip(row['predictions'], scores):
            if s >= threshold:
                full_draw.rectangle(p['bbox'], outline=(30, 230, 90), width=3)
        full.save(case_dir / '原分辨率候选框.png')
    preview.thumbnail(PREVIEW_SIZE)
    preview.save(case_dir / '原法向图.jpg', quality=90)
    overlay = preview.copy()
    draw = ImageDraw.Draw(overlay)
    sx, sy = preview.width / original_size[0], preview.height / original_size[1]
    matched = {p['gt_index'] for p in match_iou([p for p, s in zip(row['predictions'], scores) if s >= threshold], row['instances'], MATCH_IOU)}
    for index, inst in enumerate(row['instances']):
        b = json.loads(inst['bbox_xyxy'])
        draw.rectangle([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], outline=(255, 230, 30) if index in matched else (255, 65, 65), width=2)
    for p, confidence in zip(row['predictions'], scores):
        if confidence < threshold:
            continue
        b = p['bbox']
        draw.rectangle([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], outline=(30, 230, 90), width=2)
    overlay.save(case_dir / '检出对照.jpg', quality=92)
    residual = feat['residual']
    bound = max(float(np.nanquantile(np.abs(residual), .98)), .01)
    for name, array in [('补偿后局部深度.png', residual)]:
        array_preview(array, limit=bound).save(case_dir / name)
    gate, increment = enhancement_maps(feat, row['predictions'], scores, threshold)
    # 保存正式的数值证据，后续可直接读取；这是分析网格，不冒充原始分辨率深度。
    np.savez_compressed(case_dir / '分析网格数值.npz',
                        compensated_local_depth=residual, enhanced_feature=residual + increment,
                        enhancement_confidence=gate, enhancement_increment=increment,
                        proposal_score=feat['score'], common_displacement=feat['common'],
                        static_profile=feat['static'], valid=np.isfinite(residual),
                        stride=np.asarray(STRIDE), original_shape_hw=np.asarray(original_size[::-1]))
    array_preview(residual + increment, limit=bound).save(case_dir / '受限增强特征.png')
    array_preview(gate, symmetric=False, limit=1).save(case_dir / '增强可信度.png')
    # 三条曲线均为分析副本，增强曲线不是原始真实高度；两张热图固定同一色阶。
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plots = []
    choices = [(f'人工标注{j + 1}', json.loads(i['bbox_xyxy'])) for j, i in enumerate(row['instances'])]
    if not choices:
        choices = [(f'正常图报警{j + 1}', p['bbox']) for j, (p, s) in enumerate(zip(row['predictions'], scores)) if s >= threshold][:3]
    for j, (title, b) in enumerate(choices):
        x = max(0, min(residual.shape[1] - 1, int((b[0] + b[2]) / 2 / STRIDE)))
        y0 = max(0, b[1] // STRIDE - 35)
        y1 = min(residual.shape[0], b[3] // STRIDE + 35)
        rows0 = (np.arange(y0, y1) + .5) * STRIDE
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
        for col, name in [(x, '缺陷/候选中心'), (max(0, x - 25), '左侧参考'), (min(residual.shape[1] - 1, x + 25), '右侧参考')]:
            axes[0].plot(rows0, residual[y0:y1, col], lw=1, label=name)
        axes[1].plot(rows0, residual[y0:y1, x], label='补偿后分析曲线')
        axes[1].plot(rows0, (residual + increment)[y0:y1, x], label='受限增强特征')
        for ax in axes:
            ax.axvspan(b[1], b[3], color='gold', alpha=.15)
            ax.set_xlabel('原图扫描行（像素）')
            ax.set_ylabel('原始深度单位')
            ax.legend(fontsize=8)
        axes[0].set_title('与同一行附近背景比较')
        axes[1].set_title('增强前后（不作真实高度测量）')
        fig.suptitle(title + ' | ' + Path(row['depth_path']).name, fontsize=10)
        fig.tight_layout()
        filename = f'曲线_{j + 1}.png'
        fig.savefig(case_dir / filename, dpi=110)
        plt.close(fig)
        plots.append(filename)
    candidate_rows = []
    for p, confidence in zip(row['predictions'], scores):
        candidate_rows.append({'depth_path': row['depth_path'], 'normal_path': row['normal_path'], 'bbox_xyxy': json.dumps(p['bbox']),
                               'score': p['score'], 'confidence': float(confidence), 'accepted': confidence >= threshold,
                               'enhancement_allowed': confidence >= max(threshold, ENHANCEMENT_MIN_CONFIDENCE)})
    write_csv(case_dir / '候选记录.csv', candidate_rows, ['depth_path', 'normal_path', 'bbox_xyxy', 'score', 'confidence', 'accepted', 'enhancement_allowed'])
    if SAVE_DERIVED_DEPTH_TIFF:
        # 使用原始分辨率，只插值估计的共同项和增益；原始data从不写回。
        raw = tifffile.imread(row['depth_path']).astype(np.float32)
        raw[~np.isfinite(raw)] = np.nan
        for invalid_value in INVALID_VALUES:
            raw[raw == invalid_value] = np.nan
        h, w = raw.shape
        yy = (np.arange(len(feat['common'])) + .5) * STRIDE - .5
        a = np.interp(np.arange(h), yy, feat['common']).astype(np.float32)
        tilt = np.interp(np.arange(h), yy, feat['slope']).astype(np.float32)
        compensated = raw - a[:, None] - tilt[:, None] * np.linspace(-1, 1, w, dtype=np.float32)
        tifffile.imwrite(case_dir / '补偿深度_float32.tif', compensated)
        from scipy.ndimage import map_coordinates
        coords = np.meshgrid((np.arange(h) + .5) / STRIDE - .5, (np.arange(w) + .5) / STRIDE - .5, indexing='ij', sparse=True)
        # 按行块插值，避免构建额外的全幅二维坐标数组。
        for y in range(0, h, 256):
            cy, cx = np.broadcast_arrays(coords[0][y:y + 256], coords[1])
            compensated[y:y + 256] += (1 if POSITIVE_DEPTH_IS_BULGE else -1) * map_coordinates(increment, [cy, cx], order=1, mode='nearest')
        compensated[~np.isfinite(raw)] = np.nan
        tifffile.imwrite(case_dir / '增强特征_float32_非几何测量.tif', compensated)
    content = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>逐图结果</title><style>body{font:16px/1.7 Microsoft YaHei;max-width:1300px;margin:24px auto;padding:0 20px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}img{max-width:100%}pre{white-space:pre-wrap}button{padding:8px;font:inherit}</style>',
               '<h1>' + html.escape(Path(row['depth_path']).name) + '</h1>',
               '<p>绿色框：最终候选；黄色框：达到匹配门槛的人工标注；红色框：未匹配人工标注。标注只用于事后评估，未传入预处理与检测。</p>',
               '<div class="grid"><div><h3>原法向图</h3><img src="原法向图.jpg"></div><div><h3>候选与人工标注</h3><img src="检出对照.jpg"></div><div><h3>补偿后局部深度</h3><img src="补偿后局部深度.png"></div></div>',
               '<div class="grid"><div><h3>受限增强特征</h3><img src="受限增强特征.png"></div><div><h3>增强可信度</h3><img src="增强可信度.png"></div></div>',
               '<p>分析图为缩小网格上的派生结果，不是重新缩放后的原始数据。两张深度热图共用色阶；增强特征不用于测量缺陷高度。可信度是模型候选评分，不是经过概率校准的真实缺陷概率。</p>']
    for filename in plots:
        content.append('<img src="' + filename + '">')
    content.append('<p>深度路径：' + html.escape(row['depth_path']) + '</p><p>法向路径：' + html.escape(row['normal_path']) + '</p><a href="候选记录.csv">全部候选记录</a></html>')
    (case_dir / '结果解读.html').write_text(''.join(content), encoding='utf-8')
    return case_dir.relative_to(outdir).as_posix() + '/结果解读.html'


def synthetic_check(records0):
    """正常验证图上注入已知共同位移和局部凸起；不用于训练，也不当成真实设备真值。"""
    rng = np.random.default_rng(20261116)
    results = []
    normals = [r for r in records0 if r['kind'] == 'normal' and r['split'] == 'validation'][:SYNTHETIC_NORMAL_IMAGES]
    for row in normals:
        z, shape = read(row['depth_path'])
        r0, _, a0, b0, _ = compensate(z, affine=USE_AFFINE_COMMON)
        yy, xx = np.indices(z.shape)
        usable = np.flatnonzero(np.mean(np.isfinite(z), axis=0) > .95)
        if len(usable) < 30:
            continue
        cy = int(rng.uniform(.2, .8) * z.shape[0])
        cx = int(usable[int(len(usable) * rng.uniform(.35, .65))])
        sy, sx = float(rng.uniform(10, 35)), float(rng.uniform(15, 45))
        height = float(rng.choice([1., 2., 4.]))
        bubble = height * np.exp(-.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))
        y = np.arange(z.shape[0])
        motion = 10 * np.sin(2 * np.pi * y / 380 + rng.uniform(0, 6.28)) + 3 * np.sin(2 * np.pi * y / 37)
        r1, _, a1, b1, _ = compensate(z + bubble + motion[:, None], affine=USE_AFFINE_COMMON)
        r_motion, _, _, _, _ = compensate(z + motion[:, None], affine=USE_AFFINE_COMMON)
        delta = r1 - r0
        valid = np.isfinite(delta)
        inside = valid & (bubble >= height * .2)
        outside = valid & (bubble < height * .01)
        recovered = delta[inside]
        truth = bubble[inside]
        retention = float(np.dot(recovered, truth) / max(np.dot(truth, truth), 1e-9))
        motion_error = (a1 - a0) - motion
        motion_error -= np.nanmedian(motion_error)
        references = usable[np.abs(usable - cx) >= 2.5 * sx]
        middle = usable[np.abs(usable - cx) <= .5 * sx]
        contrast_retention = None
        contrast_correlation = None
        if len(references) >= 5 and len(middle):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                observed_profile = np.nanmean(delta[:, middle], axis=1) - np.nanmedian(delta[:, references], axis=1)
                truth_profile = np.mean(bubble[:, middle], axis=1) - np.median(bubble[:, references], axis=1)
            far_rows = np.abs(y - cy) > 3 * sy
            observed_profile -= np.nanmedian(observed_profile[far_rows])
            truth_profile -= np.median(truth_profile[far_rows])
            ok = np.isfinite(observed_profile)
            contrast_retention = float(np.dot(observed_profile[ok], truth_profile[ok]) / max(np.dot(truth_profile[ok], truth_profile[ok]), 1e-9))
            contrast_correlation = float(np.corrcoef(observed_profile[ok], truth_profile[ok])[0, 1])
        results.append({'sample_id': row['sample_id'], 'depth_path': row['depth_path'], 'height': height,
                        'sigma_rows_pixels': sy * STRIDE, 'sigma_columns_pixels': sx * STRIDE,
                        'motion_rmse_after_constant_alignment': float(np.sqrt(np.nanmean(motion_error ** 2))),
                        'pure_motion_residual_change_rmse': float(np.sqrt(np.nanmean((r_motion - r0) ** 2))),
                        'same_row_contrast_amplitude_retention': contrast_retention,
                        'same_row_contrast_correlation': contrast_correlation,
                        'bubble_amplitude_retention': retention,
                        'bubble_shape_correlation': float(np.corrcoef(recovered, truth)[0, 1]),
                        'background_change_rmse': float(np.sqrt(np.mean(delta[outside] ** 2)))})
    return results


def build_main_report(outdir, metric_rows, image_rows, links, parameters, synthetic, notes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    for split in ('validation', 'test'):
        rows = [r for r in metric_rows if r['split'] == split and r['iou_threshold'] == MATCH_IOU]
        if not rows:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        names = [r['method'] for r in rows]
        palette = ['#8c9ba5', '#4c93b1', '#2a9563', '#c28a40', '#8d65a6']
        axes[0].bar(names, [100 * r['recall'] for r in rows], color=palette[:len(rows)])
        axes[0].set_ylim(0, 105)
        axes[0].set_ylabel('标注实例检出比例（%）')
        axes[0].set_title(f'{split}：一对一IoU≥{MATCH_IOU}')
        axes[1].bar(names, [r['normal_alerts_per_image'] for r in rows], color=palette[:len(rows)])
        axes[1].set_title('正常图平均报警数（越低越好）')
        for ax in axes:
            ax.tick_params(axis='x', labelrotation=12)
            for rect in ax.patches:
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + .02, f'{rect.get_height():.2f}', ha='center', fontsize=9)
        fig.tight_layout()
        fig.savefig(outdir / (split + '_检出与正常报警.png'), dpi=130)
        plt.close(fig)
    table = []
    for r in metric_rows:
        table.append('<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in [r['split'], r['method'], r['iou_threshold'], f"{r['matched']}/{r['instances']}", f"{100*r['recall']:.1f}%", f"{r['normal_alerts_per_image']:.3f}", r['normal_alerts'], r['normal_images'], r['unmatched_on_defect']]) + '</tr>')
    payload = [{**r, 'detail': links.get((r['method'], r['sample_id']), '')} for r in image_rows]
    escaped = json.dumps(payload, ensure_ascii=False).replace('</', '<\\/')
    content = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>抖动补偿与多尺度候选检测</title><style>body{font:16px/1.7 Microsoft YaHei;max-width:1400px;margin:30px auto;padding:0 24px;color:#233747}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccd7df;padding:8px;text-align:left}th{background:#edf4f8}img{max-width:100%}.note{background:#fff1d4;padding:16px}select,input{font:inherit;padding:7px}pre{white-space:pre-wrap}a{color:#0867a4}</style><h1>抖动补偿与多尺度气泡候选检测</h1>
<p>顺序：共同变化估计 → 分析副本补偿 → 多尺度局部证据 → 峰分区 → 正常图参与的候选评分 → 受限增强。原法向图只用于标注和展示。</p>
<div class="note">训练集拟合候选评分模型；验证集选择阈值；固定后才运行本轮测试评估。既有测试图可能曾在历史人工可视化中出现，不能代替全新外部验证。缺陷标注存在draft及可能未穷尽缺陷的情况，所以缺陷图上未匹配候选只列待核查，不直接计算可信的精确率。正常图报警是依据“正常”标签统计。IoU0.1较宽松，必须结合0.3、0.5看定位。</div>
<h2>直观看结果</h2><p>左图越高越好，右图越低越好；参数选择只使用验证集，测试结果不能再据此调参。</p>'''
    for split in ('validation', 'test'):
        if (outdir / (split + '_检出与正常报警.png')).is_file():
            content += '<img src="' + split + '_检出与正常报警.png">'
    content += '<h2>正式统计</h2><table><tr><th>集合</th><th>方法</th><th>IoU门槛</th><th>匹配/实例</th><th>检出比例</th><th>正常报警/图</th><th>正常报警数</th><th>正常图数</th><th>缺陷图未匹配候选</th></tr>' + ''.join(table) + '</table>'
    content += '<h2>逐图排查</h2><p>输入文件名筛选；点击链接查看原图、漏检位置、增强可信度和曲线。</p><input id="q" placeholder="输入文件名"><select id="split"><option value="">全部集合</option><option>validation</option><option>test</option><option>train</option></select><table><thead><tr><th>图片</th><th>方法/集合</th><th>类型</th><th>匹配/标注</th><th>候选数</th><th>查看</th></tr></thead><tbody id="rows"></tbody></table>'
    content += '<h2>共同变化补偿的注入检验</h2><p>真实正常图分析网格上加入已知位移与凸起。pure_motion_residual_change_rmse检查只加共同位移时的稳定性；same_row_contrast检查与同行参考比较后的凸起幅值/形状；bubble_amplitude_retention检查不作同行参照的残差幅值，可能明显小于1，不能隐去。共同项高度零点不唯一，运动RMSE先对齐常数。这是受控合成检验，不能当成真实设备运动精度，也不证明全部纵向几何保真。增强会主动改变特征幅值，因此不用于几何保真评价。</p><pre>' + html.escape(json.dumps(synthetic, ensure_ascii=False, indent=2)) + '</pre>'
    content += '<h2>边界、限制与下一步</h2><pre>' + html.escape(notes) + '</pre><h2>本次参数</h2><pre>' + html.escape(json.dumps(parameters, ensure_ascii=False, indent=2)) + '</pre>'
    content += '''<script>const D=__DATA__;function render(){const t=document.getElementById('rows');t.replaceChildren();const q=document.getElementById('q').value.toLowerCase(),split=document.getElementById('split').value;D.filter(r=>(!q||r.name.toLowerCase().includes(q))&&(!split||r.split===split)).forEach(r=>{const tr=document.createElement('tr');[r.name,r.method+' / '+r.split,r.kind,r.matched+' / '+r.instances,r.predictions].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});const td=document.createElement('td');if(r.detail){const a=document.createElement('a');a.href=r.detail;a.textContent='图像与曲线';td.append(a)}else td.textContent='统计对照';tr.append(td);t.append(tr)})}document.getElementById('q').oninput=render;document.getElementById('split').onchange=render;render();</script></html>'''.replace('__DATA__', escaped)
    (outdir / '检测与增强报告.html').write_text(content, encoding='utf-8')


def compute_record(record):
    """标注不会进入本函数；缓存仅放系统临时目录，并随源文件/算法版本变化失效。"""
    depth = Path(record['depth_path'])
    info = depth.stat()
    signature = hashlib.sha256((str(depth.resolve()) + str(info.st_mtime_ns) + str(info.st_size)
                                + CORE_FINGERPRINT + str(STRIDE) + str(SCALES)
                                + str(USE_AFFINE_COMMON) + str(INVALID_VALUES)
                                + str(POSITIVE_DEPTH_IS_BULGE)).encode()).hexdigest()
    cache_dir = Path(tempfile.gettempdir()) / 'tire_multiscale_final_cache' / signature
    index_file = cache_dir / 'features.json'
    arrays_file = cache_dir / 'maps.npz'
    if USE_TEMP_CACHE and index_file.is_file() and arrays_file.is_file():
        try:
            saved = json.loads(index_file.read_text(encoding='utf-8'))
            with np.load(arrays_file) as arrays:
                feat = {key: arrays[key] for key in arrays.files}
            return {**record, **saved}, feat
        except (ValueError, OSError, KeyError):
            pass
    z, shape = read(depth)
    feat = features(z, affine=USE_AFFINE_COMMON)
    predictions, labels = detect_split(feat, PROPOSAL_THRESHOLD, PROPOSAL_LOW_RATIO, MIN_PROPOSAL_AREA)
    vectors = region_features(feat, predictions, labels)
    saved = {'predictions': predictions, 'vectors': vectors, 'shape': list(shape), 'source_signature': signature}
    if USE_TEMP_CACHE:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(arrays_file, **{key: value for key, value in feat.items() if key in
                            ('score', 'amplitude', 'scale', 'residual', 'static', 'common', 'slope', 'noise', 'distance')})
        json_write(index_file, saved)
    return {**record, **saved}, feat


def create_models(rows):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    x, y, weights = training(rows)
    if len(np.unique(y)) < 2:
        raise ValueError('训练集必须同时包含已标注缺陷候选和正常图候选。')
    # 同图特征在训练集合内左右镜像；不复制原图，也不把镜像变体移入验证/测试。
    reflected = x.copy()
    reflected[:, 25] = 1 - reflected[:, 25]
    fit_x, fit_y, fit_weights = np.r_[x, reflected], np.r_[y, y], np.r_[weights, weights] / 2
    extra = ExtraTreesClassifier(n_estimators=TREE_COUNT, max_depth=TREE_MAX_DEPTH,
                    min_samples_leaf=TREE_MIN_LEAF, max_features=.8, random_state=RANDOM_SEED, n_jobs=2)
    extra.fit(fit_x, fit_y, sample_weight=fit_weights)
    models = {}
    for name, leaves, weight in [('低误报', 15, .75), ('检出优先', 7, .25)]:
        hist = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=leaves, min_samples_leaf=6,
                       l2_regularization=1., random_state=RANDOM_SEED, early_stopping=False)
        hist.fit(fit_x, fit_y, sample_weight=fit_weights)
        models[name] = {'hist': hist, 'extra': extra, 'hist_weight': weight}
    return models, {'candidate_training_rows': len(y),
              'positive_training_rows': int(y.sum()), 'negative_training_rows': int((y == 0).sum()),
              'labels': '正样本：训练缺陷框IoU≥0.1的候选；负样本：训练正常图候选。缺陷图未标注区域不自动当负样本。',
              'mirror_augmentation': '同图特征左右镜像，仅训练集内；镜像变体不是新的独立样本。'}


def research_run():
    records0, dataset_fingerprint = load_research_records()
    # 先处理训练/验证，模型和阈值冻结后才计算本轮测试结果。
    development = []
    for i, record in enumerate([r for r in records0 if r['split'] != 'test'], 1):
        row, feat = compute_record(record)
        development.append(row)
        print(f'开发数据 {i}: {record["kind"]} / {record["split"]} / {Path(record["depth_path"]).name}，候选{len(row["predictions"])}', flush=True)
        del feat
    models, training_info = create_models(development)
    validation = [r for r in development if r['split'] == 'validation']
    frozen = {}
    curves = []
    for name, model in models.items():
        budget = NORMAL_ALERT_BUDGET_CONSERVATIVE if name == '低误报' else NORMAL_ALERT_BUDGET_BALANCED
        best, curve = select_threshold(validation, score_rows(validation, model), np.arange(.05, .951, .025), budget)
        frozen[name] = best['threshold']
        curves += [{'method': name, **r} for r in curve]
        print('验证集选择：', name, best, flush=True)
    baseline_scores = [[p['score'] for p in r['predictions']] for r in validation]
    baseline_best, curve = select_threshold(validation, baseline_scores, np.arange(PROPOSAL_THRESHOLD, 15.1, .2), NORMAL_ALERT_BUDGET_BALANCED)
    frozen['固定分数基准'] = baseline_best['threshold']
    curves += [{'method': '固定分数基准', **r} for r in curve]
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    outdir = OUTPUT_ROOT / stamp
    outdir.mkdir(parents=True, exist_ok=False)
    bundle = {'models': models, 'thresholds': frozen, 'feature_names': FEATURE_NAMES,
              'core_fingerprint': CORE_FINGERPRINT, 'dataset_fingerprint': dataset_fingerprint,
              'parameters': editable_parameters(), 'training': training_info}
    joblib.dump(bundle, outdir / '候选评分模型.joblib')
    json_write(outdir / '冻结参数与训练信息.json', {k: v for k, v in bundle.items() if k != 'models'})
    write_csv(outdir / '验证集阈值对照.csv', curves)
    print('模型与阈值已冻结，开始本轮测试评估。', flush=True)
    test_rows = []
    for i, record in enumerate([r for r in records0 if r['split'] == 'test'], 1):
        row, feat = compute_record(record)
        test_rows.append(row)
        print(f'测试数据 {i}: {Path(record["depth_path"]).name}，候选{len(row["predictions"])}', flush=True)
        del feat
    all_rows = development + test_rows
    metric_rows, image_rows, links = [], [], {}
    for split in ('train', 'validation', 'test'):
        rows = [r for r in all_rows if r['split'] == split]
        for method in ('固定分数基准', '低误报', '检出优先'):
            scores = [[p['score'] for p in r['predictions']] for r in rows] if method == '固定分数基准' else score_rows(rows, models[method])
            for iou in (.1, .3, .5):
                metrics, details = evaluate_rows(rows, scores, frozen[method], iou)
                metric_rows.append({'split': split, 'method': method, 'iou_threshold': iou, **metrics})
                if iou == MATCH_IOU:
                    image_rows += [{'method': method, **d} for d in details]
    for row in all_rows:
        if row['split'] not in EXPORT_DETAIL_SPLITS:
            continue
        _, feat = compute_record(row)
        model = models[OPERATING_MODE]
        scores = score_rows([row], model)[0]
        detail = export_case(row, feat, scores, frozen[OPERATING_MODE], outdir)
        links[(OPERATING_MODE, row['sample_id'])] = detail
        del feat
    write_csv(outdir / '分集合检测统计.csv', metric_rows)
    write_csv(outdir / '逐图检测统计.csv', [{k: (json.dumps(v, ensure_ascii=False) if k == 'pairs' else v) for k, v in r.items()} for r in image_rows])
    # 同一实例按形态及人工干扰等级汇总，分组会重叠，不把它们相加当总数。
    group_rows = []
    for split in ('validation', 'test'):
        for method, model in models.items():
            rows = [r for r in all_rows if r['split'] == split]
            scores = score_rows(rows, model)
            grouped = {}
            for row, ss in zip(rows, scores):
                pred = [p for p, s in zip(row['predictions'], ss) if s >= frozen[method]]
                hit = {p['gt_index'] for p in match_iou(pred, row['instances'], MATCH_IOU)}
                for j, inst in enumerate(row['instances']):
                    tags = [('形态', tag) for tag in (json.loads(inst.get('morphologies') or '[]') or ['unknown'])]
                    tags += [('干扰等级', inst.get('interference_level', 'unknown'))]
                    for key in tags:
                        v = grouped.setdefault(key, [0, 0]);v[0] += j in hit;v[1] += 1
            for (dimension, tag), (tp, n) in grouped.items():
                group_rows.append({'split': split, 'method': method, 'dimension': dimension, 'tag': tag,
                                   'matched': tp, 'instances': n, 'recall': tp / n})
    write_csv(outdir / '形态与干扰分组统计.csv', group_rows)
    synthetic = synthetic_check(records0)
    write_csv(outdir / '已知位移与凸起注入检验.csv', synthetic)
    notes = '''1. 当前数据只有气泡类别，不能据此宣称已经检测缺胶或杂质。补偿副本保留正负残差，增强只针对正向气泡证据。
2. 同步仅用于理解共同变化，不再作为缺陷进入分析的硬门槛；不要求严格单调、固定椭圆或全区域70%通过。
3. 共同项是图像中的广域变化代理，不是经位移传感器验证的径向跳动真值。USE_AFFINE_COMMON=True时还包括每行的横向一次梯度，不应把它都解释为径向运动。
4. 非贯穿局部缺陷是当前假设，宽缺陷仍可能污染共同项；真实几何保真需额外真值验证。
5. 学习模型把归一化胎宽位置作为软特征之一，并在训练集合内部镜像这些特征，减轻只记住左/右侧的偏差，不直接裁掉右边缘。镜像不能代替靠右真实缺陷的验证；降低右侧报警不等于证明右侧缺陷保留。
6. 4×4分析网格适用于本批较大标注区域，约10像素的小缺陷只有少数格点，尚未验证。提高分辨率须重训并重做验证，不可直接沿用模型。
7. 增强需要高于检测的额外可信度门槛，幅值有上限，仍可能增强误报；原始深度、补偿深度和增强特征应同时保留。下游模型不应只看增强结果。
8. 这里评估的是传统候选检测。尚未训练独立深度学习检测器，不能把本报告当成增强后深度学习精度提升证据。
9. 低误报与检出优先是两档权衡，不是后一档各项都更好。训练集结果只用于诊断，不作泛化结论。
10. 本轮试过单纯降低阈值、仅横向不变响应、候选融合、去除/镜像位置特征等方案。部分方案增加了条纹候选，未作为默认主流程。'''
    build_main_report(outdir, metric_rows, image_rows, links, editable_parameters(), synthetic, notes)
    json_write(outdir / '运行完成.json', {'completed_at': datetime.now().isoformat(), 'source_dataset_fingerprint': dataset_fingerprint,
               'images': len(all_rows), 'frozen_thresholds': frozen, 'training': training_info,
               'metrics': metric_rows, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print('正式报告：', outdir / '检测与增强报告.html', flush=True)
    return outdir


def predict_run():
    source = Path(DEPTH_PATH).expanduser().resolve()
    if source.is_file():
        paths = [source]
    elif source.is_dir():
        candidates = source.rglob('*') if DEPTH_SEARCH_RECURSIVE else source.iterdir()
        paths = sorted([p for p in candidates if p.is_file() and p.suffix.lower() in ('.tif', '.tiff')], key=lambda p: str(p).casefold())
        if NORMAL_PATH is not None:
            raise ValueError('文件夹模式NORMAL_PATH须为None，逐张自动配对。')
    else:
        raise FileNotFoundError('DEPTH_PATH不是现有图像或文件夹。')
    if not paths:
        raise ValueError('输入文件夹没有TIFF深度图。')
    model_path = Path(MODEL_PATH) if MODEL_PATH else next(iter(sorted(OUTPUT_ROOT.glob('*/候选评分模型.joblib'), reverse=True)), None)
    if model_path is None:
        raise FileNotFoundError('请先把RUN_MODE设为research运行一次，以训练/验证候选评分模型；随后切换predict。')
    bundle = joblib.load(model_path)
    if bundle['core_fingerprint'] not in COMPATIBLE_CORE_FINGERPRINTS or bundle['feature_names'] != FEATURE_NAMES:
        raise ValueError('模型与当前算法版本不一致，请重跑research；不能悄悄沿用旧模型。')
    trained_params = bundle.get('parameters', {})
    for key in ('STRIDE', 'SCALES', 'USE_AFFINE_COMMON', 'PROPOSAL_THRESHOLD', 'PROPOSAL_LOW_RATIO', 'MIN_PROPOSAL_AREA', 'INVALID_VALUES', 'POSITIVE_DEPTH_IS_BULGE'):
        if str(trained_params.get(key)) != str(editable_parameters().get(key)):
            raise ValueError(f'{key}已变化，请重跑research训练与校准，或恢复训练时参数。')
    outdir = OUTPUT_ROOT / ('预测_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    outdir.mkdir(parents=True, exist_ok=False)
    model = bundle['models'][OPERATING_MODE]
    threshold = bundle['thresholds'][OPERATING_MODE] if DETECTION_THRESHOLD_OVERRIDE is None else DETECTION_THRESHOLD_OVERRIDE
    outcomes = []
    for i, depth in enumerate(paths, 1):
        print(f'[{i}/{len(paths)}] {depth}', flush=True)
        try:
            if depth.suffix.lower() not in ('.tif', '.tiff'):
                raise ValueError('只接受原始TIFF深度图。')
            if NORMAL_PATH:
                normal = Path(NORMAL_PATH)
            else:
                matches = list(Path(NORMAL_SEARCH_ROOT).rglob(depth.name + '_normal.png'))
                if len(matches) != 1:
                    raise ValueError(f'法向图匹配数量为{len(matches)}，须唯一匹配“深度文件名_normal.png”。')
                normal = matches[0]
            with tifffile.TiffFile(depth) as tif:
                shape = tif.series[0].shape
            with Image.open(normal) as im:
                if tuple(im.size) != tuple(shape[::-1]):
                    raise ValueError('法向与深度尺寸不一致，禁止自动缩放配对。')
            record = {'sample_id': depth.stem + '__' + hashlib.sha256(str(depth).encode()).hexdigest()[:8],
                      'depth_path': str(depth), 'normal_path': str(normal), 'split': 'predict',
                      'kind': 'unknown', 'instances': []}
            row, feat = compute_record(record)
            scores = score_rows([row], model)[0]
            detail = export_case(row, feat, scores, threshold, outdir)
            outcomes.append({'depth_path': str(depth), 'status': 'ok', 'accepted': sum(s >= threshold for s in scores), 'detail': detail})
        except Exception as exc:
            outcomes.append({'depth_path': str(depth), 'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'})
            print('本张失败，继续：', outcomes[-1]['error'], flush=True)
    json_write(outdir / '批量运行记录.json', {'model_path': str(model_path), 'operating_mode': OPERATING_MODE,
               'threshold': threshold, 'parameters': editable_parameters(), 'images': outcomes})
    body = '<!doctype html><meta charset="utf-8"><h1>批量预测结果</h1><p>候选由深度计算，法向仅展示；新数据是否在训练分布内尚未验证。</p>'
    for row in outcomes:
        if row['status'] == 'ok':
            body += '<p><a href="' + row['detail'] + '">' + html.escape(Path(row['depth_path']).name) + '</a>：候选' + str(row['accepted']) + '处</p>'
        else:
            body += '<p>' + html.escape(row['depth_path'] + '：' + row['error']) + '</p>'
    (outdir / '预测报告.html').write_text(body, encoding='utf-8')
    print('预测报告：', outdir / '预测报告.html', flush=True)
    if any(r['status'] == 'failed' for r in outcomes):
        raise RuntimeError('部分图像处理失败；成功结果已保存，失败原因见批量运行记录.json。')
    return outdir


def editable_parameters():
    return {key: (str(value) if isinstance(value, Path) else value) for key, value in globals().items()
            if key.isupper() and key not in ('CORE_FINGERPRINT', 'FEATURE_NAMES')
            and isinstance(value, (str, int, float, bool, tuple, Path, type(None)))}


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if not isinstance(STRIDE, int) or STRIDE < 1:
        raise ValueError('STRIDE必须是正整数。')
    if OPERATING_MODE not in ('低误报', '检出优先'):
        raise ValueError('OPERATING_MODE只能为低误报或检出优先。')
    if MATCH_IOU != .1:
        raise ValueError('训练正候选和主阈值校准目前按IoU0.1定义；其他IoU只作附加统计，不要只改MATCH_IOU。')
    resolved = OUTPUT_ROOT.resolve()
    data_root = (PROJECT_ROOT / 'data').resolve()
    if resolved == data_root or data_root in resolved.parents:
        raise ValueError('输出不能写入原始data目录。')
    if RUN_MODE == 'research':
        return research_run()
    if RUN_MODE == 'predict':
        return predict_run()
    if RUN_MODE == 'compare':
        return compare_run()
    raise ValueError('RUN_MODE只能为research、predict或compare。')


def compare_run():
    """正式对照入口；同一模型不补偿的消融不重新训练，不根据测试结果改参数。"""
    import importlib.util
    root = Path(COMPARISON_RUN_DIR) if COMPARISON_RUN_DIR else next(iter(sorted(
        [p for p in OUTPUT_ROOT.iterdir() if (p / '运行完成.json').is_file()], reverse=True)), None)
    if root is None:
        raise FileNotFoundError('没有已完成的research结果。')
    bundle = joblib.load(root / '候选评分模型.joblib')
    if bundle['core_fingerprint'] not in COMPATIBLE_CORE_FINGERPRINTS:
        raise ValueError('当前核心参数与待对照模型不一致。')
    records0, fingerprint = load_research_records()
    if fingerprint != bundle['dataset_fingerprint']:
        raise ValueError('数据版本改变，请重跑research，不混用不同数据的比较。')
    records0 = [r for r in records0 if r['split'] in ('validation', 'test')]
    old_path = PROJECT_ROOT / '单图纵向扫线筛选.py'
    spec = importlib.util.spec_from_file_location('tire_old_comparison', old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old_rows, no_comp_rows = [], []
    for i, record in enumerate(records0, 1):
        print(f'对照 {i}/{len(records0)}：{Path(record["depth_path"]).name}', flush=True)
        row, feat = compute_record(record)
        # 只改变共同项补偿，保持相同静态基形及其余响应计算。
        evidence = feat['residual'] + (1 if POSITIVE_DEPTH_IS_BULGE else -1) * feat['common'][:, None]
        saved_compensate = globals()['compensate']
        try:
            def identity_compensate(z, affine=False):
                # features在下方统一处理深度正负方向，此处转换回原始方向。
                r = z if POSITIVE_DEPTH_IS_BULGE else -z
                return r, feat['static'], np.zeros(z.shape[0]), np.zeros(z.shape[0]), r
            globals()['compensate'] = identity_compensate
            uncorrected = features(evidence, affine=False)
        finally:
            globals()['compensate'] = saved_compensate
        predictions, labels = detect_split(uncorrected, PROPOSAL_THRESHOLD, PROPOSAL_LOW_RATIO, MIN_PROPOSAL_AREA)
        uncorrected['static'] = feat['static']
        no_comp_rows.append({**record, 'predictions': predictions, 'vectors': region_features(uncorrected, predictions, labels)})
        z = tifffile.imread(record['depth_path']).astype(np.float32)
        z[~np.isfinite(z)] = np.nan
        for value in old.INVALID_VALUES:
            z[z == value] = np.nan
        trace = old.smooth_observed(z, old.TRACE_SMOOTH_SIGMA_ROWS)
        sync, _ = old.screen_synchrony(trace)
        residual = trace - old.robust_median(trace, axis=0)[None, :]
        common = old.robust_median(residual, axis=1)
        common[np.isfinite(residual).sum(axis=1) < old.MIN_COMMON_REFERENCE_POINTS] = np.nan
        residual -= common[:, None]
        if old.LOCAL_BASELINE_SIGMA_ROWS > 0:
            residual -= old.smooth_observed(residual, old.LOCAL_BASELINE_SIGMA_ROWS)
        if not old.POSITIVE_DEPTH_IS_BULGE:
            residual *= -1
        _, _, regions = old.classify_regions(residual, sync)
        predictions = [{'bbox': [r['x0'], r['y0'], r['x1_exclusive'], r['y1_exclusive']], 'score': 1.}
                       for r in regions if r['classification'] == '气泡候选']
        old_rows.append({**record, 'predictions': predictions, 'vectors': []})
    metrics, image_rows = [], []
    for method, rows in [('原扫线规则', old_rows), ('不补偿_同一评分器', no_comp_rows)]:
        for split in ('validation', 'test'):
            part = [r for r in rows if r['split'] == split]
            scores = [[1.] * len(r['predictions']) for r in part] if method == '原扫线规则' else score_rows(part, bundle['models']['检出优先'])
            threshold = .5 if method == '原扫线规则' else bundle['thresholds']['检出优先']
            for iou in (.1, .3, .5):
                stats, detail = evaluate_rows(part, scores, threshold, iou)
                metrics.append({'method': method, 'split': split, 'iou_threshold': iou, **stats})
                if iou == MATCH_IOU:
                    image_rows.extend({'method': method, **d} for d in detail)
    write_csv(root / '补偿消融与旧规则统计.csv', metrics)
    write_csv(root / '补偿消融与旧规则逐图.csv', [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in r.items()} for r in image_rows])
    old_params = {k: v for k, v in vars(old).items() if k.isupper() and isinstance(v, (str, int, float, bool, tuple, type(None))) and k != 'HTML'}
    json_write(root / '对照参数记录.json', {'old_script_sha256': hashlib.sha256(old_path.read_bytes()).hexdigest(),
                'old_parameters': old_params, 'new_model': str(root / '候选评分模型.joblib'),
                'interpretation': '同评分器不补偿是配对消融，未重新训练；不能代替分别训练的下游深度学习比较。'})
    print('对照完成：', root / '补偿消融与旧规则统计.csv', flush=True)
    return root


def _pa_corr(a,b):
    ok=np.isfinite(a)&np.isfinite(b)
    return float(np.corrcoef(a[ok],b[ok])[0,1]) if ok.sum()>5 and np.std(a[ok])>1e-8 and np.std(b[ok])>1e-8 else None


def _pa_fill(a):
    out=np.array(a,dtype='f',copy=True)
    for col in range(out.shape[1]):
        ok=np.isfinite(out[:,col]);ids=np.flatnonzero(ok)
        if len(ids)<10:raise ValueError('分析带有效行不足')
        out[:,col]=np.interp(np.arange(len(out)),ids,out[ids,col])
    return out


def _pa_integrate(qs,length):
    """只把训练侧带的差分作为边；不读留出带或人工框。"""
    rr=[];cc=[];targets=[];weights=[]
    for lag,q in qs.items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            med=np.nanmedian(q,axis=1);mad=1.4826*np.nanmedian(np.abs(q-med[:,None]),axis=1)
        ok=np.isfinite(med);ids=np.flatnonzero(ok)
        rr.extend(ids);cc.extend(ids+lag);targets.extend(med[ok]);weights.extend(1/np.maximum(mad[ok],MOTION_NOISE_FLOOR)**2)
    rr=np.asarray(rr);cc=np.asarray(cc);targets=np.asarray(targets);weights=np.asarray(weights)
    edges=np.arange(len(rr));A=coo_matrix((np.r_[-np.ones(len(rr)),np.ones(len(rr))],(np.r_[edges,edges],np.r_[rr,cc])),shape=(len(rr),length)).tocsr()
    anchor=coo_matrix(([max(weights.sum(),1)],([0],[0])),shape=(length,length)).tocsr()
    out=spsolve(A.T@diags(weights)@A+anchor,A.T@(weights*targets));out-=np.median(out)
    if not np.isfinite(out).all():raise ValueError('差分图不可积或连接不足')
    return out.astype('f')


def _pa_bands(z):
    ids=np.flatnonzero(np.mean(np.isfinite(z),axis=0)>MIN_COLUMN_VALID_FRACTION)
    if len(ids)<ANALYSIS_BANDS*3:raise ValueError('有效胎宽不足以分带')
    trim=max(1,int(len(ids)*REFERENCE_EDGE_TRIM_FRACTION));ids=ids[trim:-trim]
    bands=np.array_split(ids,ANALYSIS_BANDS)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        centered=z-np.nanmedian(z,axis=0)[None,:]
        traces=np.stack([np.nanmedian(centered[:,b],axis=1) for b in bands],axis=1)
    return bands,traces


def _pa_deltas(z,bands,lag):
    diff=z[lag:]-z[:-lag]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.stack([np.nanmedian(diff[:,b],axis=1) for b in bands],axis=1)


def _pa_one(z,record):
    bands,traces=_pa_bands(z);filled=_pa_fill(traces);filled-=filled.mean(0)
    _,s,v=np.linalg.svd(filled,full_matrices=False);loading=v[0];k=len(bands)
    pc_energy=float(s[0]**2/np.sum(s*s));const_cos=float(abs(loading.sum())/np.sqrt(k))
    participation=float(1/(k*np.sum(loading**4)))
    qs={lag:_pa_deltas(z,bands,lag) for lag in ANALYSIS_LAGS if lag<len(z)}
    a_odd=_pa_integrate({lag:q[:,::2] for lag,q in qs.items()},len(z))
    a_even=_pa_integrate({lag:q[:,1::2] for lag,q in qs.items()},len(z))
    a_all=_pa_integrate(qs,len(z));repro=_pa_corr(a_odd,a_even)
    perlag=[];rng=np.random.default_rng(ANALYSIS_SEED)
    for lag,q in qs.items():
        observed=np.nanmedian(q[:,1::2],axis=1);predicted=a_odd[lag:]-a_odd[:-lag]
        ok=np.isfinite(observed)&np.isfinite(predicted);obs=observed[ok];pred=predicted[ok]
        denom=max(float(np.sum(obs**2)),1e-8);cv=1-float(np.sum((obs-pred)**2))/denom
        shifted=[]
        for _ in range(ANALYSIS_NULL_SHIFTS):
            shift=int(rng.integers(max(5,len(obs)//10),max(6,len(obs)*9//10)))
            shifted.append(1-float(np.sum((obs-np.roll(pred,shift))**2))/denom)
        qq=np.nan_to_num(q);mean=qq.mean(1);coherence=float(k*np.sum(mean**2)/max(float(np.sum(qq**2)),1e-8))
        signs=np.sign(np.nanmedian(q,axis=1));mask=np.abs(np.nanmedian(q,axis=1))>MOTION_NOISE_FLOOR
        sign_fraction=float(np.mean((np.sign(q[mask])==signs[mask,None]))) if mask.any() else None
        perlag.append({'lag_pixels':lag*STRIDE,'heldout_increment_R2':cv,'shift_null_R2':float(np.median(shifted)),'constant_direction_energy':coherence,'active_same_sign_fraction':sign_fraction})
    closure=[]
    for lag in (1,4,16,64):
        if 2*lag>=len(z):continue
        q1=np.nanmedian(_pa_deltas(z,bands,lag),axis=1);q2=np.nanmedian(_pa_deltas(z,bands,2*lag),axis=1)
        error=q1[:-lag]+q1[lag:]-q2
        closure.append(float(np.nanmedian(np.abs(error))/(np.nanmedian(np.abs(q2))+MOTION_NOISE_FLOOR)))
    # 原算法的共同项只用于事后的一致性比较，不参与上述分带与留出检验。
    residual,static,common,_,uncomp=compensate(z)
    agreement=_pa_corr(a_all,common)
    result={'sample_id':record['sample_id'],'name':Path(record['depth_path']).name,'split':record['split'],
        'kind':record['kind'],'group':record['group'],'pc1_band_energy':pc_energy,
        'pc1_constant_cosine':const_cos,'pc1_participation':participation,
        'cross_band_motion_correlation':repro,'heldout_increment_R2_mean':float(np.mean([p['heldout_increment_R2'] for p in perlag])),
        'shift_null_R2_mean':float(np.mean([p['shift_null_R2'] for p in perlag])),
        'constant_direction_energy_mean':float(np.mean([p['constant_direction_energy'] for p in perlag])),
        'cycle_closure_normalized_median':float(np.median(closure)),
        'analysis_vs_compensation_correlation':agreement,'valid_fraction':float(np.isfinite(z).mean()),
        'label_used_to_estimate_motion':False}
    perlag=[{**{key:result[key] for key in ('sample_id','kind','split','name')},**p} for p in perlag]
    local=[];blocked=np.zeros(z.shape,bool)
    for inst in record['instances']:
        x0,y0,x1,y1=json.loads(inst['bbox_xyxy']);blocked[max(0,y0//STRIDE):min(z.shape[0],int(np.ceil(y1/STRIDE))),max(0,x0//STRIDE):min(z.shape[1],int(np.ceil(x1/STRIDE)))]=True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for inst in record['instances']:
            x0,y0,x1,y1=[int(round(v/STRIDE)) for v in json.loads(inst['bbox_xyxy'])];x1=max(x0+1,x1);y1=max(y0+1,y1)
            yy=slice(max(0,y0),min(z.shape[0],y1));left=max(0,x0-max(20,x1-x0));right=min(z.shape[1],x1+max(20,x1-x0))
            bg=np.zeros(z.shape[1],bool);bg[left:x0]=True;bg[x1:right]=True
            region=uncomp[yy,x0:x1];ref=np.where(~blocked[yy][:,bg],uncomp[yy][:,bg],np.nan)
            if ref.shape[1]<10:continue
            contrast=np.nanmedian(region,axis=1)-np.nanmedian(ref,axis=1)
            after=np.nanmedian(residual[yy,x0:x1],axis=1)-np.nanmedian(np.where(~blocked[yy][:,bg],residual[yy][:,bg],np.nan),axis=1)
            # 同行常数项严格抵消，数值接近只是代数检查，不是独立几何保真证据。
            local.append({'sample_id':record['sample_id'],'instance_id':inst['instance_id'],'split':record['split'],
                'same_row_contrast_median':float(np.nanmedian(contrast)),
                'same_row_contrast_q90':float(np.nanpercentile(contrast,90)),
                'same_row_contrast_change_RMSE':float(np.sqrt(np.nanmean((contrast-after)**2))),
                'area_morphology':inst.get('morphologies','[]'),'on_common':inst.get('on_common_displacement',''),
                'side_reference_fraction':float(np.isfinite(ref).mean()),
                'interpretation':'同行背景高差代数不变性检查，不等于真实气泡高度保持率'})
    return result,perlag,local,{'traces':filled,'odd':a_odd,'even':a_even,'all':a_all,'common':common,'residual':residual}


def _pa_injections(records):
    pool=[r for r in records if r['kind']=='normal' and r['split']=='train']
    groups=sorted({r['group'] for r in pool});normals=[]
    if not groups:
        raise ValueError('前置受控注入需要正常训练图；请检查数据与划分。')
    for index,group in enumerate(groups):
        quota=ANALYSIS_NORMAL_INJECTIONS//len(groups)+(index<ANALYSIS_NORMAL_INJECTIONS%len(groups))
        normals.extend([r for r in pool if r['group']==group][:quota])
    output=[]
    for row in normals:
        z,_=read(row['depth_path']);_,_,base,_,_=compensate(z);h,w=z.shape
        cols=np.flatnonzero(np.mean(np.isfinite(z),axis=0)>.9);center=float(np.median(cols));yr=np.arange(h,dtype='f');xr=np.arange(w,dtype='f')
        wave=3*np.sin(yr/70)+1.2*np.sin(yr/19)
        _,_,only_motion,_,_=compensate(z+wave[:,None])
        motion_only_error=only_motion-base-wave;motion_only_error-=np.median(motion_only_error)
        for fraction in (.10,.25,.45,.65):
            sigma=max(3,fraction*len(cols)/2.355);bubble=4*np.exp(-.5*((yr-h*.52)/25)**2)[:,None]*np.exp(-.5*((xr-center)/sigma)**2)[None,:]
            altered=z+wave[:,None]+bubble;_,_,estimate,_,_=compensate(altered)
            movement_error=estimate-base-wave;movement_error-=np.median(movement_error)
            # 只去共同项，不去静态形状，隔离共同补偿对注入缺陷的污染。
            recovered=(altered-estimate[:,None])-(z-base[:,None])
            recovered-=np.nanmedian(recovered[yr<h*.2])
            support=(np.abs(yr-h*.52)<75)[:,None]&(np.abs(xr-center)<max(15,3*sigma))[None,:]&np.isfinite(recovered)
            gain=float(np.sum(recovered[support]*bubble[support])/max(np.sum(bubble[support]**2),1e-8))
            output.append({'sample_id':row['sample_id'],'group':row['group'],'fwhm_fraction_of_valid_width':fraction,
                'motion_RMSE_raw_units':float(np.sqrt(np.mean(movement_error**2))),
                'pure_motion_RMSE_raw_units':float(np.sqrt(np.mean(motion_only_error**2))),
                'injected_bubble_projection_gain':gain,'amplitude_raw_units':4.,'known_motion':True,
                'interpretation':'受控注入，真实气泡可不同；宽度为FWHM比例，不是异常列占比'})
    return output


def _pa_stratified_outputs(metric, injection, out):
    """按母图集合和纹理分层；两类均衡注入结果随正式analysis模式一并生成。"""
    import matplotlib.pyplot as plt
    from collections import Counter
    stratified=[]
    keys=('pc1_band_energy','pc1_constant_cosine','heldout_increment_R2_mean',
          'shift_null_R2_mean','cycle_closure_normalized_median')
    for split in sorted({r['split'] for r in metric}):
        for group in sorted({r['group'] for r in metric}):
            for kind in ('normal','defect'):
                part=[r for r in metric if r['split']==split and r['group']==group and r['kind']==kind]
                for key in keys:
                    values=[float(r[key]) for r in part if r.get(key) not in (None,'')]
                    values=[v for v in values if np.isfinite(v)]
                    if values:
                        stratified.append({'split':split,'group':group,'kind':kind,'metric':key,
                                           'images':len(values),'median':float(np.median(values))})
    write_csv(out/'按集合与纹理分层统计.csv',stratified)
    if not injection:
        raise ValueError('受控注入无有效结果，不能输出占位统计。')
    write_csv(out/'两类均衡宽度注入.csv',injection)
    samples={r['sample_id']:r['group'] for r in injection}
    dose=[]
    for fraction in sorted({r['fwhm_fraction_of_valid_width'] for r in injection}):
        values=[r['injected_bubble_projection_gain'] for r in injection
                if r['fwhm_fraction_of_valid_width']==fraction]
        dose.append({'FWHM_fraction':fraction,'gain_median':float(np.median(values)),
                     'gain_min':float(np.min(values)),'gain_max':float(np.max(values))})
    balanced={'samples':len(samples),'groups':dict(Counter(samples.values())),
              'cases':len(injection),'pure_motion_RMSE_median':float(np.median(
                  [r['pure_motion_RMSE_raw_units'] for r in injection])),
              'dose_response':dose,'file':'两类均衡宽度注入.csv',
              'status':'本次analysis统一运行，按纹理均衡选择正常训练图；与宽度占比受控注入.csv为同一数据'}
    fig,ax=plt.subplots(figsize=(8,4.5))
    for group,color,label in [('no_stripes','#d67b42','无条纹干净'),
                              ('wide_spacing','#337f9a','大间隔条纹干净')]:
        for sid in sorted(sid for sid,g in samples.items() if g==group):
            rows=[r for r in injection if r['sample_id']==sid]
            ax.plot([r['fwhm_fraction_of_valid_width'] for r in rows],
                    [r['injected_bubble_projection_gain'] for r in rows],'-o',color=color,alpha=.5)
        if group in samples.values():
            ax.plot([],[],color=color,label=label)
    ax.axhline(1,ls='--',color='gray');ax.axhline(0,ls=':',color='gray');ax.legend()
    ax.set_xlabel('气泡FWHM与有效胎宽之比');ax.set_ylabel('已知气泡投影幅值增益 1为保持')
    ax.set_title('宽缓气泡对共同项估计的影响 正常训练图受控注入')
    fig.tight_layout();fig.savefig(out/'两类均衡注入边界.png',dpi=160);plt.close(fig)
    return stratified,balanced


def pattern_analysis_run():
    """事后提出的机制诊断：不承诺结果与补偿结论一致，负证据同样输出。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    records,fingerprint=load_research_records();records=[r for r in records if r['split'] in ANALYSIS_SPLITS]
    out=ANALYSIS_OUTPUT/datetime.now().strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=True)
    metric=[];lagrows=[];local=[];examples=[]
    for index,row in enumerate(records,1):
        print('前置模式诊断',index,len(records),Path(row['depth_path']).name,flush=True)
        z,_=read(row['depth_path']);stat,lags,loc,fields=_pa_one(z,row);metric.append(stat);lagrows.extend(lags);local.extend(loc)
        # 每类前两张只负责展示，统计仍用全部开发集，不挑好看的结果。
        if sum(x['kind']==row['kind'] for x in examples)<2:
            fig,axs=plt.subplots(3,1,figsize=(10,8));stride=max(1,len(z)//1400);xx=np.arange(len(z))[::stride]*STRIDE
            axs[0].plot(xx,fields['traces'][::stride,::3],alpha=.7,lw=.7);axs[0].set_title('只减每列固定零点的分带轨迹，没有先去共同项')
            axs[1].plot(xx,fields['odd'][::stride],label='奇数带估计');axs[1].plot(xx,fields['even'][::stride],label='留出偶数带估计',ls='--');axs[1].legend();axs[1].set_title('两组不同胎宽区域是否独立看见相同起伏')
            axs[2].plot(xx,fields['all'][::stride],label='模式分析估计');axs[2].plot(xx,fields['common'][::stride],label='现有补偿共同项',ls='--');axs[2].legend();axs[2].set_title('与已有补偿事后一致性，不是运动真值验证')
            for ax in axs:ax.set_xlabel('扫描行坐标 原始像素');ax.set_ylabel('相对高度 原始单位')
            fig.tight_layout();name=f'例图{len(examples)+1}.png';fig.savefig(out/name,dpi=130);plt.close(fig);examples.append({'kind':row['kind'],'name':Path(row['depth_path']).name,'figure':name})
    injection=_pa_injections(records)
    write_csv(out/'逐图模式证据.csv',metric);write_csv(out/'多间距留出检验.csv',lagrows);write_csv(out/'实例同行差异检查.csv',local);write_csv(out/'宽度占比受控注入.csv',injection)
    stratified,balanced=_pa_stratified_outputs(metric,injection,out)
    rng=np.random.default_rng(ANALYSIS_SEED);groupstats=[]
    for kind in ('normal','defect'):
        subset=[r for r in metric if r['kind']==kind]
        for key in ('pc1_band_energy','pc1_constant_cosine','pc1_participation','cross_band_motion_correlation','heldout_increment_R2_mean','shift_null_R2_mean','constant_direction_energy_mean','cycle_closure_normalized_median','analysis_vs_compensation_correlation'):
            v=np.array([r[key] for r in subset if r[key] is not None]);boots=np.median(v[rng.integers(len(v),size=(ANALYSIS_BOOTSTRAPS,len(v)))],axis=1)
            groupstats.append({'kind':kind,'metric':key,'images':len(v),'median':float(np.median(v)),'q25':float(np.percentile(v,25)),'q75':float(np.percentile(v,75)),'image_bootstrap_CI95':np.percentile(boots,[2.5,97.5]).tolist()})
    fig,axs=plt.subplots(1,3,figsize=(15,4.5));colors={'normal':'#477ca8','defect':'#d97936'}
    for kind in ('normal','defect'):
        s=[r for r in metric if r['kind']==kind];axs[0].scatter([r['pc1_band_energy'] for r in s],[r['pc1_constant_cosine'] for r in s],s=19,alpha=.6,label=kind,color=colors[kind]);axs[1].scatter([r['shift_null_R2_mean'] for r in s],[r['heldout_increment_R2_mean'] for r in s],s=19,alpha=.6,label=kind,color=colors[kind])
    axs[0].set_xlabel('24带第一主成分能量占比');axs[0].set_ylabel('PC1与整排共同方向的余弦');axs[0].set_title('低秩不自动等于共同位移');axs[0].legend()
    axs[1].set_xlabel('循环错位负对照R² 均值');axs[1].set_ylabel('独立留出带R² 均值');axs[1].set_title('一个点一张图 留出宽度验证')
    for fraction in (.10,.25,.45,.65):
        vals=[r['injected_bubble_projection_gain'] for r in injection if r['fwhm_fraction_of_valid_width']==fraction];axs[2].scatter([fraction]*len(vals),vals,color='#14846b')
    axs[2].axhline(1,ls='--',color='gray');axs[2].set_xlabel('注入气泡FWHM / 有效胎宽');axs[2].set_ylabel('气泡投影幅值增益 1表示保留');axs[2].set_title('共同项与宽气泡的可辨识边界')
    fig.tight_layout();fig.savefig(out/'模式证据总览.png',dpi=150);plt.close(fig)
    summary={'created_at':datetime.now().isoformat(),'source_fingerprint':fingerprint,'images':len(records),'splits':ANALYSIS_SPLITS,'bands':ANALYSIS_BANDS,'group_statistics':groupstats,
        'same_row_contrast_change_RMSE_median':float(np.median([r['same_row_contrast_change_RMSE'] for r in local])),
        'instance_checks':len(local),'injection_cases':len(injection),'examples':examples,
        'balanced_injection':balanced,'split_texture_statistics':stratified,
        'research_status':'补偿结果启发后提出的机制诊断，未经独立新采集验证；不以一致性筛选或删去负结果',
        'limitations':['共同项是几何代理，不是实测运动','高跨带一致也可能是真实广域表面结构','模式分析与补偿共享差分模型，相关高不能当独立真实性证明','PCA只作用于24带轨迹，不能称完整分辨率二维PCA','同行差异保持是代数性质，不等于缺陷绝对高度保真']}
    json_write(out/'分析摘要.json',summary)
    rows=''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in (r['kind'],r['metric'],r['images'],round(r['median'],4),[round(x,4) for x in r['image_bootstrap_CI95']]))+'</tr>' for r in groupstats)
    page='<!doctype html><meta charset="utf-8"><title>实验一前置模式分析</title><body style="font:16px/1.7 Microsoft YaHei;max-width:1200px;margin:30px auto"><h1>共同变化与局部气泡的可辨识模式</h1><p>先在未经逐行补偿的数据中寻找共同方向，再用另一组胎宽区域检验，最后与补偿结果比较。此分析是补偿结果启发后的事后机制研究，不能伪装成独立先验发现。所有开发图均纳入，保留负证据。</p><img style="width:100%" src="模式证据总览.png"><p>左图：第一主成分是否接近整排共同升降方向。中图：奇数带估计能否预测偶数带；循环错位是负对照。右图：已知气泡变宽时，补偿可能同时消去气泡的一部分；这明确限定模型适用范围。R²可为负，表示比零差分预测更差，不截断为0。</p><table border="1" cellspacing="0" cellpadding="6"><tr><th>类别</th><th>统计量</th><th>图像数</th><th>中位数</th><th>按图bootstrap 95%区间</th></tr>'+rows+'</table>'+''.join(f'<h3>{html.escape(r["name"])}</h3><img style="width:100%" src="{r["figure"]}">' for r in examples)+'<p>统计单位为独立图像。分带共同性不是气泡分类准确率；真实广域形变与运动仍可能不可辨识。<a href="分析摘要.json">摘要</a> · <a href="逐图模式证据.csv">逐图CSV</a> · <a href="多间距留出检验.csv">分间距CSV</a> · <a href="宽度占比受控注入.csv">注入CSV</a></p></body>'
    extra='<h2>按纹理均衡的宽度注入检验</h2><p>高斯凸起变宽时可能混入共同项。投影增益为负，表示相对于原始底图的注入差分被过补偿，不等于真实轮胎气泡变成凹坑。</p><img style="max-width:100%" src="两类均衡注入边界.png"><p><a href="两类均衡宽度注入.csv">均衡注入数据</a> · <a href="按集合与纹理分层统计.csv">按集合与纹理分层统计</a></p>'
    page=page.replace('</body>',extra+'</body>')
    (out/'前置模式分析报告.html').write_text(page,encoding='utf-8');print('模式分析报告：',out/'前置模式分析报告.html',flush=True)
    return out



def _pd_value(values, quantile=50):
    v=np.asarray(values);v=v[np.isfinite(v)]
    return float(np.percentile(v,quantile)) if v.size else None


def _pd_box(box,shape):
    x0,y0,x1,y1=box;h,w=shape
    return [max(0,min(w-1,int(np.floor(x0/STRIDE)))),max(0,min(h-1,int(np.floor(y0/STRIDE)))),
            max(1,min(w,int(np.ceil(x1/STRIDE)))),max(1,min(h,int(np.ceil(y1/STRIDE))))]


def _pd_maps(z):
    """模式阶段只逐列中心化、作横向零和差异，不调用compensate或检测评分器。"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        x=z-np.nanmedian(z,axis=0)[None,:]
    if not POSITIVE_DEPTH_IS_BULGE:x=-x
    valid=np.isfinite(x);distance=distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]
    maps=[]
    for sy,sx in PATTERN_SCALES:
        # 先在每行取归一化的窄核减宽核，再沿扫描向平滑，保留行常数抵消性质。
        dx=smooth(x,0,sx)-smooth(x,0,3*sx)
        maps.append(smooth(dx,sy,0))
    noise=1.4826*smooth(np.abs(x-smooth(x,0,1)),12,6)
    return x,np.stack(maps),noise,distance


def _pd_roi(x,maps,noise,distance,box,blocked=None):
    box=[int(v) for v in box]
    h,w=x.shape;x0,y0,x1,y1=_pd_box(box,x.shape);bw=x1-x0;bh=y1-y0
    if min(bw,bh)<2:return None,None
    pad=max(8,bh);ya=max(0,y0-pad);yb=min(h,y1+pad)
    xa=max(0,x0-bw);xb=min(w,x1+bw)
    cx0=x0+int(bw*.2);cx1=max(cx0+1,x1-int(bw*.2))
    guard=max(1,int(bw*.1));ref=np.zeros(w,bool)
    ref[max(0,x0-bw):max(0,x0-guard)]=True;ref[min(w,x1+guard):min(w,x1+bw)]=True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        core=np.nanmedian(x[ya:yb,cx0:cx1],axis=1)
        side=x[ya:yb,ref].copy()
        if blocked is not None:side[np.asarray(blocked[ya:yb][:,ref])]=np.nan
        background=np.nanmedian(side,axis=1) if side.shape[1] else np.full(yb-ya,np.nan)
        rows=np.arange(ya,yb);inside=(rows>=y0)&(rows<y1);outside=~inside
        diff=core-background
        offset=_pd_value(diff[outside]);diff=diff-(offset if offset is not None else 0)
        amplitude=_pd_value(diff[inside],90)
        baseline=_pd_value(diff[outside],50)
        amplitude=None if amplitude is None or baseline is None else amplitude-baseline
        delta=np.diff(diff);quiet=outside[:-1]&outside[1:]
        fluct=_pd_value(np.abs(delta[quiet]-(_pd_value(delta[quiet]) or 0)))
        fluct=None if fluct is None else 1.4826*fluct/np.sqrt(2)
        scale_values=[_pd_value(m[y0:y1,x0:x1],90) for m in maps]
        available=np.array([v if v is not None else -np.inf for v in scale_values]);best=int(np.argmax(available))
        best_value=float(available[best]) if np.isfinite(available[best]) else None
        count=sum(v is not None and best_value is not None and v>max(PATTERN_MIN_RESPONSE,.5*best_value) for v in scale_values)
        support=np.isfinite(x[y0:y1,x0:x1]);ref_fraction=float(np.isfinite(side).mean()) if side.size else 0.
        localnoise=_pd_value(noise[y0:y1,x0:x1]);localdistance=_pd_value(distance[y0:y1,x0:x1],10)
        profile_smooth=smooth(diff[:,None],1,0)[:,0]
        dd=profile_smooth[inside];okay=np.isfinite(dd)
        updown=None
        if okay.sum()>5:
            dd=np.interp(np.arange(len(dd)),np.flatnonzero(okay),dd[okay]);peak=int(np.argmax(dd))
            increments=np.diff(dd);up= increments[:peak];down=increments[peak:]
            if len(up)>0 and len(down)>0:updown=float((np.sum(up>=0)+np.sum(down<=0))/len(increments))
        valid_cols=np.flatnonzero(np.mean(np.isfinite(x),axis=0)>.9)
        result={'bbox_xyxy':json.dumps(box),'roi_valid_fraction':float(support.mean()),
            'side_valid_fraction':ref_fraction,'paired_contrast_raw':amplitude,
            'quiet_difference_noise':fluct,'paired_contrast_snr':amplitude/max(PATTERN_NOISE_FLOOR,fluct) if amplitude is not None and fluct is not None else None,
            'multiscale_response_raw':best_value,'positive_scale_count':count,'best_scale_index':best,
            'best_sigma_rows_px':PATTERN_SCALES[best][0]*STRIDE,'best_sigma_columns_px':PATTERN_SCALES[best][1]*STRIDE,
            'scale_responses':json.dumps(scale_values),'local_noise_raw':localnoise,
            'response_over_noise':best_value/max(PATTERN_NOISE_FLOOR,localnoise) if best_value is not None and localnoise is not None else None,
            'edge_distance_p10_px':None if localdistance is None else localdistance*STRIDE,
            'rise_then_fall_fraction':updown,'width_fraction':bw/max(1,len(valid_cols)),
            'height_px':bh*STRIDE,'width_px':bw*STRIDE,
            'profile_inside_corr':_pa_corr(core[inside],background[inside]),
            'profile_outside_corr':_pa_corr(core[outside],background[outside]),
            'diagnostic_usable':bool(ref_fraction>=PATTERN_MIN_SIDE_VALID and support.mean()>=PATTERN_MIN_ROI_VALID)}
        payload={'rows':rows*STRIDE,'core':core,'background':background,'difference':diff,'box':np.array(box),
            'patch':x[ya:yb,xa:xb],'evidence':maps[best,ya:yb,xa:xb],
            'extent':np.array([xa*STRIDE,xb*STRIDE,yb*STRIDE,ya*STRIDE]),'scales':available}
        return result,payload


def _pd_global(z,record):
    bands,traces=_pa_bands(z);filled=_pa_fill(traces);filled-=filled.mean(0)
    _,s,v=np.linalg.svd(filled,full_matrices=False);loading=v[0]
    q=_pa_deltas(z,bands,PATTERN_COMMON_LAG)
    med=np.nanmedian(q,axis=1);active=np.abs(med)>PATTERN_NOISE_FLOOR
    broad=np.nanmean(np.sign(q[active])==np.sign(med[active,None]),axis=1) if active.any() else []
    mean=np.nanmean(q,axis=1,keepdims=True)
    projection=float(np.nansum(np.square(mean)*np.isfinite(q).sum(1,keepdims=True))/max(np.nansum(q*q),1e-8))
    return {'sample_id':record['sample_id'],'name':Path(record['depth_path']).name,'kind':record['kind'],'split':record['split'],'group':record['group'],
        'pc1_energy':float(s[0]**2/np.sum(s*s)),'pc1_constant_cosine':float(abs(loading.sum())/np.sqrt(len(bands))),
        'active_same_direction_fraction':_pd_value(broad),'common_increment_energy_fraction':projection,
        'lag_raw_pixels':PATTERN_COMMON_LAG*STRIDE,'valid_fraction':float(np.isfinite(z).mean())}


def pattern_design_run():
    """原始深度上的模式对照→可观测规律→补偿和增强设计。无模型预测作模式标签。"""
    from collections import defaultdict,Counter
    from sklearn.metrics import roc_auc_score
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    records,fingerprint=load_research_records();records=[r for r in records if r['split'] in ANALYSIS_SPLITS]
    out=PATTERN_OUTPUT/datetime.now().strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    scratch=Path(tempfile.gettempdir())/'tire_pattern_design'/out.name;scratch.mkdir(parents=True,exist_ok=True)
    normals=defaultdict(list);jobs=defaultdict(list);ordered=[]
    for row in records:
        if row['kind']=='normal':normals[(row['split'],row['group'])].append(row)
    counters=Counter();pair_index=0
    for row in records:
        if row['kind']!='defect':continue
        for inst in row['instances']:
            pair_index+=1;pair=f'p{pair_index:04d}';key=(row['split'],row['group']);pool=normals[key]
            if not pool:raise ValueError('缺少同集合、同纹理的正常图作对照')
            normal=pool[counters[key]%len(pool)];counters[key]+=1
            meta={'pair_id':pair,'instance_id':inst['instance_id'],'morphology':inst.get('morphologies','[]'),
                  'interference':inst.get('interference_level',''),'on_common':inst.get('on_common_displacement','')}
            box=json.loads(inst['bbox_xyxy'])
            jobs[row['sample_id']].append({**meta,'role':'bubble','box':box})
            jobs[normal['sample_id']].append({**meta,'role':'normal_matched','box':box})
    allrows=[];globals0=[];audit=[];skipped=[]
    for i,record in enumerate(records,1):
        print('原始模式识别',i,len(records),Path(record['depth_path']).name,flush=True)
        z,shape=read(record['depth_path']);x,maps,noise,distance=_pd_maps(z)
        globals0.append(_pd_global(z,record))
        blocked=np.zeros(z.shape,bool)
        for inst in record['instances']:
            x0,y0,x1,y1=_pd_box(json.loads(inst['bbox_xyxy']),z.shape);blocked[y0:y1,x0:x1]=True
        # 不按响应挑正常配对：保留对应缺陷的尺度和列位置，在有效行位置按固定种子抽样。
        local_jobs=list(jobs[record['sample_id']]);rng=np.random.default_rng(PATTERN_SEED+i)
        if record['kind']=='normal':
            peak=np.max(np.nan_to_num(maps,nan=-np.inf),axis=0);mask=np.isfinite(x)&(distance*STRIDE<PATTERN_EDGE_WIDTH_PX)&(distance>=2)
            if mask.any():
                flat=int(np.argmax(np.where(mask,peak,-np.inf)));yy,xx=np.unravel_index(flat,x.shape)
                half=PATTERN_EDGE_BOX_PX//(2*STRIDE)
                local_jobs.append({'pair_id':'','instance_id':'','morphology':'[]','interference':'','on_common':'',
                    'role':'normal_edge_hard','box':[max(0,xx-half)*STRIDE,max(0,yy-half)*STRIDE,min(x.shape[1],xx+half)*STRIDE,min(x.shape[0],yy+half)*STRIDE]})
        for job in local_jobs:
            box=list(job['box'])
            if job['role']=='normal_matched':
                bw=box[2]-box[0];bh=box[3]-box[1];cx=(box[0]+box[2])/2
                if bw>shape[1] or bh>shape[0]:
                    skipped.append({'pair_id':job['pair_id'],'reason':'正常图尺寸不足','sample_id':record['sample_id']});continue
                bx0=int(np.clip(cx-bw/2,0,shape[1]-bw));candidates=rng.permutation(np.linspace(0,max(0,shape[0]-bh),25).astype(int))
                found=False
                for by0 in candidates:
                    candidate=[bx0,int(by0),bx0+bw,int(by0)+bh];a,b,c,d=_pd_box(candidate,x.shape)
                    if np.isfinite(x[b:d,a:c]).mean()>=PATTERN_MIN_ROI_VALID:box=candidate;found=True;break
                if not found:
                    skipped.append({'pair_id':job['pair_id'],'reason':'同列位置有效支持不足','sample_id':record['sample_id']});continue
            result,payload=_pd_roi(x,maps,noise,distance,box,blocked if job['role']=='bubble' else None)
            if result is None:
                skipped.append({'pair_id':job['pair_id'],'reason':'ROI过小','sample_id':record['sample_id']});continue
            result={**result,**{k:v for k,v in job.items() if k!='box'},'sample_id':record['sample_id'],
                'name':Path(record['depth_path']).name,'depth_path':record['depth_path'],'split':record['split'],'group':record['group']}
            allrows.append(result)
            if job['role']=='bubble':np.savez_compressed(scratch/(job['pair_id']+'.npz'),**payload)
        # 固定掩膜下注入已知共同行变化：检查零和差异的响应，直接连接“保什么、去什么”。
        if i<=PATTERN_INVARIANCE_IMAGES:
            wave=(3*np.sin(np.arange(len(z))/33)+1.2*np.sin(np.arange(len(z))/9)).astype('f')
            sx=PATTERN_SCALES[2][1];sy=PATTERN_SCALES[2][0]
            base=maps[2];changed=smooth(smooth(x+wave[:,None],0,sx)-smooth(x+wave[:,None],0,3*sx),sy,0)
            diff=changed-base
            audit.append({'sample_id':record['sample_id'],'rmse_raw':float(np.sqrt(np.nanmean(diff*diff))),'max_abs_raw':float(np.nanmax(np.abs(diff))),
                'known_added_wave_rms':float(np.sqrt(np.mean(wave*wave))),'mask_fixed':True})
        if i%10==0:
            json_write(scratch/'部分计算记录.json',{'completed_images':i,'regions':allrows,'global':globals0,'audit':audit,'skipped':skipped})
    write_csv(out/'逐图共同模式.csv',globals0);write_csv(out/'气泡与正常区域模式.csv',allrows)
    write_csv(out/'共同项零和响应核验.csv',audit)
    if skipped:write_csv(out/'不可用配对记录.csv',skipped)
    return _pd_report(out,fingerprint,allrows,globals0,audit,skipped,scratch)


def _pd_report(out,fingerprint,allrows,globals0,audit,skipped,scratch):
    from collections import Counter
    from sklearn.metrics import roc_auc_score
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    stats=[];keys=('paired_contrast_raw','paired_contrast_snr','multiscale_response_raw','positive_scale_count',
                  'local_noise_raw','response_over_noise','edge_distance_p10_px','rise_then_fall_fraction','width_fraction')
    for role in ('bubble','normal_matched','normal_edge_hard'):
        part=[r for r in allrows if r['role']==role]
        for key in keys:
            values=[r[key] for r in part if r[key] is not None and np.isfinite(r[key])]
            if values:stats.append({'role':role,'metric':key,'regions':len(values),'median':float(np.median(values)),
                'q25':float(np.percentile(values,25)),'q75':float(np.percentile(values,75))})
    write_csv(out/'分组模式统计.csv',stats)
    lookup={(r['pair_id'],r['role']):r for r in allrows if r['pair_id']};pairs=[];separation=[]
    for pair in sorted({r['pair_id'] for r in allrows if r['pair_id']}):
        b=lookup.get((pair,'bubble'));n=lookup.get((pair,'normal_matched'))
        if b and n:pairs.append((b,n))
    for split in ('train','validation','all'):
        part=[(b,n) for b,n in pairs if split=='all' or b['split']==split]
        for key in ('paired_contrast_raw','paired_contrast_snr','multiscale_response_raw','response_over_noise','positive_scale_count'):
            available=[(b,n) for b,n in part if b[key] is not None and n[key] is not None
                and (not key.startswith('paired_') or (b['diagnostic_usable'] and n['diagnostic_usable']))]
            if not available:continue
            bv=np.array([b[key] for b,n in available]);nv=np.array([n[key] for b,n in available]);auc=roc_auc_score([1]*len(bv)+[0]*len(nv),np.r_[bv,nv])
            separation.append({'split':split,'metric':key,'pairs':len(available),'bubble_median':float(np.median(bv)),
                'normal_median':float(np.median(nv)),'paired_bubble_greater_fraction':float(np.mean(bv>nv)),'descriptive_region_AUROC':float(auc)})
    write_csv(out/'同纹理尺度位置配对对照.csv',separation)
    morph=[]
    for token in ('oval','broad_shallow','irregular','pointed','ridge'):
        selected=[r for r in allrows if r['role']=='bubble' and token in r['morphology']]
        if selected:morph.append({'morphology':token,'instances':len(selected),'width_median_px':_pd_value([r['width_px'] for r in selected]),
            'contrast_median':_pd_value([r['paired_contrast_raw'] for r in selected if r['paired_contrast_raw'] is not None]),
            'multiscale_response_median':_pd_value([r['multiscale_response_raw'] for r in selected if r['multiscale_response_raw'] is not None])})
    if morph:write_csv(out/'形态分层统计.csv',morph)
    # 画图按原始标注/配对全量结果；示例选择规则公开，允许弱证据与失败例入选。
    fig,axs=plt.subplots(1,3,figsize=(15,4.7));colors={'normal':'#397cac','defect':'#cb7040'}
    for kind,label0 in [('normal','正常图'),('defect','缺陷图')]:
        rows=[r for r in globals0 if r['kind']==kind]
        axs[0].scatter([r['pc1_energy'] for r in rows],[r['pc1_constant_cosine'] for r in rows],s=16,alpha=.7,label=label0,color=colors[kind])
    axs[0].set(xlabel='首成分能量占比',ylabel='与整排同升同降方向相似度',title='共同运动模式：多处一起变化');axs[0].legend()
    metrics=[('paired_contrast_raw','中心比同行背景多高'),('positive_scale_count','有正响应的尺度数')]
    for ax,(key,title) in zip(axs[1:],metrics):
        valid_pairs=[(b,n) for b,n in pairs if b[key] is not None and n[key] is not None
                     and (key!='paired_contrast_raw' or (b['diagnostic_usable'] and n['diagnostic_usable']))]
        vals=[[pair[index][key] for pair in valid_pairs] for index in (0,1)]
        ax.boxplot(vals,tick_labels=['气泡','配对正常'],showfliers=False);ax.set_title(title);ax.set_ylabel('原始深度单位' if key=='paired_contrast_raw' else '8个尺度中的数量')
        for j,vs in enumerate(vals,1):ax.scatter(j+np.random.default_rng(PATTERN_SEED).uniform(-.12,.12,len(vs)),vs,s=9,alpha=.35)
    fig.tight_layout();fig.savefig(out/'图1_共同模式与局部差异.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(15,4.8))
    for role,color,label0 in [('bubble','#cb7040','气泡'),('normal_matched','#397cac','配对正常'),('normal_edge_hard','#8565a8','正常边缘高响应')]:
        rows=[r for r in allrows if r['role']==role and r['multiscale_response_raw'] is not None and r['local_noise_raw'] is not None]
        axs[0].scatter([r['local_noise_raw'] for r in rows],[r['multiscale_response_raw'] for r in rows],s=18,alpha=.65,color=color,label=label0)
    axs[0].set(xlabel='局部噪声 原始单位',ylabel='多尺度局部响应 原始单位',title='高响应不一定是气泡');axs[0].set_xscale('symlog',linthresh=.2);axs[0].set_yscale('symlog',linthresh=.2);axs[0].legend(fontsize=8)
    bs=[r for r in allrows if r['role']=='bubble'];counts=Counter(r['best_scale_index'] for r in bs)
    axs[1].bar(range(len(PATTERN_SCALES)),[counts[i] for i in range(len(PATTERN_SCALES))],color='#cb7040');axs[1].set_xticks(range(len(PATTERN_SCALES)),[f'{y*STRIDE}×{x*STRIDE}' for y,x in PATTERN_SCALES],rotation=50);axs[1].set(xlabel='最佳分析尺度 σ行×σ列 原始像素',ylabel='气泡实例数',title='一个固定尺度不够')
    monotonic=[r['rise_then_fall_fraction'] for r in bs if r['rise_then_fall_fraction'] is not None]
    axs[2].hist(monotonic,bins=np.linspace(0,1,11),color='#397cac');axs[2].axvline(.7,color='gray',ls='--');axs[2].set(xlabel='局部差异曲线先升后降符合比例',ylabel='气泡实例数',title='真实气泡不全满足规则单峰')
    fig.tight_layout();fig.savefig(out/'图2_尺度形态与噪声.png',dpi=150);plt.close(fig)
    selected=[]
    for token in ('oval','broad_shallow','irregular','pointed','ridge'):
        rows=[r for r in bs if token in r['morphology']]
        if rows:
            rows=sorted(rows,key=lambda r:r['paired_contrast_raw'] if r['paired_contrast_raw'] is not None else -np.inf)
            selected.append((rows[len(rows)//2],'该标签中局部高差接近中位数'))
    usable=[r for r in bs if r['paired_contrast_raw'] is not None and r['diagnostic_usable']]
    if usable:
        selected.extend([(min(usable,key=lambda r:r['paired_contrast_raw']),'局部差异最弱的可用例'),
                         (min(usable,key=lambda r:r['edge_distance_p10_px'] or 0),'距缺测边缘最近的可用例')])
    selected.extend((r,'人工标签为叠加共同位移的首例') for r in bs if r['on_common']=='yes')
    examples=[];seen=set()
    for row,reason in selected:
        if row['pair_id'] in seen:continue
        seen.add(row['pair_id'])
        if len(examples)>=PATTERN_MAX_EXAMPLES:break
        payload=np.load(scratch/(row['pair_id']+'.npz'));box=payload['box'];fig,axs=plt.subplots(2,2,figsize=(12,8))
        for ax,key,title in [(axs[0,0],'patch','只扣静态列基形：共同起伏仍在'),(axs[0,1],'evidence','同行差异：局部凸起是否留下')]:
            data=payload[key];lim=max(.1,float(np.nanpercentile(np.abs(data),97)))
            im=ax.imshow(data,extent=payload['extent'],aspect='auto',cmap='coolwarm',vmin=-lim,vmax=lim);ax.add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,color='lime',lw=1.2));ax.set_title(title);ax.set_xlabel('胎宽列 原始像素');ax.set_ylabel('扫描行 原始像素');fig.colorbar(im,ax=ax,label='原始深度单位')
        axs[1,0].plot(payload['rows'],payload['core'],label='框中央轨迹');axs[1,0].plot(payload['rows'],payload['background'],label='同行左右背景');axs[1,0].axvspan(box[1],box[3],color='#cf7c43',alpha=.15);axs[1,0].legend();axs[1,0].set(xlabel='扫描行 原始像素',ylabel='列中心化高度',title='一起起伏 与 额外鼓起')
        axs[1,1].plot(payload['rows'],payload['difference'],color='#cb7040');axs[1,1].axhline(0,color='gray',lw=.7);axs[1,1].axvspan(box[1],box[3],color='#cf7c43',alpha=.15);axs[1,1].set(xlabel='扫描行 原始像素',ylabel='中心减同行背景 原始单位',title='相减后：局部差异的形状')
        fig.suptitle(row['name']+'  '+row['instance_id']+'\n'+reason,fontsize=11);fig.tight_layout();name='例图_'+row['pair_id']+'.png';fig.savefig(out/name,dpi=130);plt.close(fig)
        examples.append({'name':row['name'],'instance_id':row['instance_id'],'figure':name,'selection_reason':reason})
    strata=[]
    for dimension in ('morphology','interference','on_common'):
        categories=sorted({r[dimension] for r in allrows if r['role']=='bubble'})
        for category in categories:
            group=[r for r in allrows if r['role']=='bubble' and r[dimension]==category]
            for metric in ('paired_contrast_raw','multiscale_response_raw','positive_scale_count','rise_then_fall_fraction'):
                vals=[r[metric] for r in group if r[metric] is not None and (metric!='paired_contrast_raw' or r['diagnostic_usable'])]
                if vals:strata.append({'dimension':dimension,'category':category,'metric':metric,'instances':len(vals),'median':float(np.median(vals))})
    write_csv(out/'形态与共同干扰分层.csv',strata)
    common_stats={}
    for kind in ('normal','defect'):
        rows=[r for r in globals0 if r['kind']==kind]
        common_stats[kind]={'images':len(rows),**{k:_pd_value([r[k] for r in rows if r[k] is not None]) for k in ('pc1_energy','pc1_constant_cosine','active_same_direction_fraction','common_increment_energy_fraction')}}
    summary={'created_at':datetime.now().isoformat(),'source_fingerprint':fingerprint,'images':len(globals0),
        'region_counts':dict(Counter(r['role'] for r in allrows)),'complete_pairs':len(pairs),'skipped_pairs':skipped,
        'common_statistics':common_stats,'group_statistics':stats,'paired_comparisons':separation,'morphology_statistics':morph,
        'stratified_statistics':strata,'best_scale_counts':dict(counts),'monotonic_fraction_below_0_7':float(np.mean(np.array(monotonic)<.7)) if monotonic else None,
        'invariance_audit':audit,'examples':examples,
        'protocol':{'splits':ANALYSIS_SPLITS,'pattern_input':'原始深度只逐列中心化；未调用共同项补偿器和学习评分器',
            'bubble_labels':'人工标注框，仅提取诊断区域，不作为全图运动估计输入',
            'normal_control':'同集合同纹理，保留框尺度和列位置，固定种子随机行位置；只按有效率排除',
            'edge_control':'每张正常图边缘带内最高多尺度响应，故为困难对照，不与随机正常混合算准确率',
            'statistics':'区域描述性统计与配对排序，不是检测准确率；同图多实例不当作独立置信样本',
            'paper_order':'模式识别→规律归纳→补偿增强设计→结果验证；叙述顺序不用于声明真实开发时间先后'},
        'parameters':{k:globals()[k] for k in globals() if k.startswith('PATTERN_') and k!='PATTERN_OUTPUT'}}
    json_write(out/'模式识别摘要.json',summary)
    table_rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (r['split'],r['metric'],r['pairs'],round(r['bubble_median'],3),round(r['normal_median'],3),round(r['paired_bubble_greater_fraction'],3)))+'</tr>' for r in separation if r['split']=='all')
    bridges=[('跨胎宽的共同方向与同步起伏','逐图PCA载荷和多带差分同向比例','用多列稳健共识估计每行共同项，不用单列高点代表抖动'),
        ('固定纵向结构与随扫描变化的共同项可区分','Z(t+l,u)−Z(t,u)消去静态列基形','用多行间距差分建立运动图，融合不同间距降低积分漂移'),
        ('气泡表现为局部额外高差，而非整幅绝对高点','中心与同行背景的差值及正常区域配对对照','补偿只减整行共同量，随后看二维局部背景对比'),
        ('气泡尺度、长宽与局部曲线形态不同','8尺度响应分布、最佳尺度与单峰符合比例','使用多尺度各向异性证据，不硬性要求椭圆或逐点单调'),
        ('正常边缘也可能产生局部高响应','正常边缘困难对照的响应、噪声与有效支持','引入噪声、边缘支持和候选评分；只对较可信证据作有上限增强')]
    write_csv(out/'模式规律到方法设计.csv',[dict(zip(('模式规律','观测依据','对应方法'),r)) for r in bridges])
    bridge_html=''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in row)+'</tr>' for row in bridges)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>模式识别如何导出补偿增强</title><style>body{font:16px/1.8 Microsoft YaHei;max-width:1200px;margin:32px auto;padding:0 20px;color:#23313b}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #cdd6df;padding:10px;text-align:left}th{background:#edf2f6}img{max-width:100%}h2{margin-top:36px}a{color:#176a9e}summary{cursor:pointer;font-weight:600}</style><h1>模式识别如何导出补偿与增强</h1><p>研究问题：气泡和共同起伏都可能是凸起，凭什么只去掉共同变化、留下并突出气泡？本部分从原始深度中的两种空间模式入手：多处同步变化，以及局部相对背景的额外变化。模式分析不调用已有补偿器或候选评分器。</p><h2>先看逻辑对应关系</h2><table><tr><th>识别出的模式或待检验规律</th><th>怎样观察</th><th>因此怎样设计后续方法</th></tr>'''+bridge_html+'''</table><h2>1 共同起伏与局部额外高差</h2><img src="图1_共同模式与局部差异.png"><p>左图每点是一张图：越靠右上越接近“整排一起变化”。中图比较人工框中央与同行背景的额外高差，排除参考不足区域；右图比较多尺度正响应的持续情况。这些是模式对照，不是自动检测成绩。</p><h2>2 形态差异与边缘伪响应</h2><img src="图2_尺度形态与噪声.png"><p>左图的边缘困难对照由正常图边缘的最高响应选出，用于检验“高响应能否直接当气泡”；它不代表随机正常区域分布。中图显示不同气泡需要不同尺度，尺度为平滑σ而非框尺寸。右图说明局部曲线是否普遍满足先升后降，0.7虚线仅对照旧规则，不据此重新判标签。</p><h2>3 配对的统计数值</h2><p>正常区域与气泡保持同集合、同纹理、相同尺度和列位置，仅随机扫描行位置。行位置不要求跨图对齐。区域可能来自同一幅图，因此本表是描述性比较，不使用区域数虚增独立样本量。</p><table><tr><th>集合</th><th>指标</th><th>有效配对数</th><th>气泡中位数</th><th>正常中位数</th><th>气泡高于配对正常比例</th></tr>'''+table_rows+'''</table><h2>4 逐例看中心和背景怎样变化</h2><p>绿色框为人工框，浅橙区为缺陷所在扫描行范围。例图包含标签中位例、弱差异例与边缘例，选择理由写在图中；曲线不理想的样本同样保留。</p>'''+''.join('<details><summary>'+html.escape(e['name']+' · '+e['selection_reason'])+'</summary><img loading="lazy" src="'+e['figure']+'"></details>' for e in examples)+'''<h2>5 连接后续补偿与增强</h2><p>共同方向 → 差分共识估计；局部相对高差 → 仅扣共同项并保留局部证据；尺度变化 → 多尺度二维对比；噪声可冒充凸起 → 可靠度约束与受限增强。这是方法设计的因果逻辑。各模块的实际效果在后续补偿检测实验中验证，不能仅凭模式对照宣称几何无损或增强有效。</p><p><a href="../../补偿检测/20261116_221215_416916/检测与增强报告.html">继续看补偿增强实验</a> · <a href="模式识别摘要.json">完整摘要与协议</a> · <a href="气泡与正常区域模式.csv">逐区域数据</a> · <a href="同纹理尺度位置配对对照.csv">训练验证分开统计</a> · <a href="模式规律到方法设计.csv">模式与设计对应表</a></p></html>'''
    (out/'模式识别与方法设计报告.html').write_text(page,encoding='utf-8')
    print('模式识别结果：',out,flush=True)
    return out



CORE_PARAMETER_NAMES = ('STRIDE','SCALES','MIN_BLOCK_VALID_FRACTION','MIN_COLUMN_VALID_FRACTION',
 'REFERENCE_EDGE_TRIM_FRACTION','MIN_STABLE_COLUMNS','MIN_COMMON_PAIR_POINTS','MOTION_LAGS','MOTION_NOISE_FLOOR',
 'USE_AFFINE_COMMON','SCORE_NOISE_FLOOR','STRUCTURED_NOISE_WEIGHT','STRUCTURED_NOISE_FLOOR','MIN_LOCAL_SUPPORT',
 'EDGE_MIN_DISTANCE','EDGE_RELIABLE_DISTANCE','PROPOSAL_THRESHOLD','PROPOSAL_LOW_RATIO','MIN_PROPOSAL_AMPLITUDE',
 'MIN_PROPOSAL_AREA','MIN_PROPOSAL_EXTENT_PIXELS','PEAK_SEPARATION_CELLS','PEAK_SUPPORT_SIGMAS','INVALID_VALUES',
 'POSITIVE_DEPTH_IS_BULGE')

# ===== 全纹理论文结果4.1—4.4；与历史两类入口分离，核心算法不改写 =====
def _pf_clean(value):
    if isinstance(value,dict):return {str(k):_pf_clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_pf_clean(v) for v in value]
    if isinstance(value,np.ndarray):return _pf_clean(value.tolist())
    if isinstance(value,np.generic):return _pf_clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,Path):return str(value)
    return value


def _pf_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    write_csv(path,[_pf_clean(r) for r in rows],fields or ['sample_id'])


def _pf_load():
    """恢复全库原划分，严格验证旧样本未跨集合；不写01或标注表。"""
    import importlib.util
    from collections import defaultdict
    base=PROJECT_ROOT/'outputs'/'step01_数据准备'
    def mod(name,path):
        spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    m=mod('paper_full_split01',PROJECT_ROOT/'实验步骤'/'step01_数据检查与划分.py')
    images=m.read_csv(base/'images.csv');instances=m.read_csv(base/'instances.csv')
    checks=json.loads((base/'checks.json').read_text(encoding='utf-8'))
    for name in ('images','instances'):
        if m.sha256(base/(name+'.csv'))!=checks['annotation_tables_sha256'][name]:raise ValueError('标注表已修改，请重跑01后再运行全库实验。')
    grouped=defaultdict(list)
    for i in instances:grouped[i['sample_id']].append(i)
    eligible=[r for r in images if r.get('review_status') not in m.EXCLUDED_STATUSES and not any(i.get('scope')=='full_width' for i in grouped[r['sample_id']])]
    reconstructed={sid:s for s,ids in m.split_records(eligible).items() for sid in ids}
    previous=json.loads((base/'splits.json').read_text(encoding='utf-8'))['splits']
    for s,ids in previous.items():
        for sid in ids:
            if reconstructed.get(sid)!=s:raise ValueError('重建全库划分与历史不一致：'+sid)
    records=[];seen={};audit=[]
    for r in images:
        d=Path(r['depth_path']);n=Path(r['normal_path']);digest=m.sha256(d)
        if digest in seen:raise ValueError('重复深度数据：'+str(d))
        seen[digest]=str(d)
        with tifffile.TiffFile(d) as f:shape=list(f.series[0].shape)
        with Image.open(n) as im:
            if list(im.size)!=shape[::-1]:raise ValueError('两图尺寸不同：'+str(d))
        target=[]
        for i in grouped[r['sample_id']]:
            morph=json.loads(i.get('morphologies') or '[]')
            reason='included' if len(morph)==1 and morph[0] in PAPER_MORPHOLOGIES else '条状或形态未填'
            if '框边界取双支模型候选' in i.get('notes',''):reason='用户确认存在，模型候选边界未精修'
            if reason=='included':target.append(i)
            audit.append({**i,'paper_inclusion':reason,'image_interference':r['interference_level']})
        records.append({'sample_id':r['sample_id'],'kind':'defect','group':r['stripe_pattern'],'subgroup':r['surface_detail'],
            'texture':r['stripe_pattern']+'_'+r['surface_detail'],'interference':r['interference_level'],
            'split':reconstructed.get(r['sample_id'],'analysis_only'),'depth_path':str(d),'normal_path':str(n),
            'depth_sha256':digest,'shape_hw':shape,'instances':target,'all_instances':grouped[r['sample_id']]})
    normalroot=PROJECT_ROOT/'data'/'正常无缺陷';normals=[]
    for n in sorted((normalroot/'法向量图').rglob('*.png')):
        rel=n.relative_to(normalroot/'法向量图');folder=rel.parts[0]
        group=next(v for k,v in [('大间隔条纹','wide_spacing'),('小间隔条纹','narrow_spacing'),('无条纹','no_stripes')] if folder.startswith(k))
        detail=next(v for k,v in [('干净','clean'),('带H字符','h_mark'),('带小底纹','fine_texture')] if folder.endswith(k))
        if not n.name.endswith('_normal.png'):raise ValueError('正常图命名无对应规则：'+str(n))
        d=normalroot/'深度图'/rel.parent/n.name[:-11];digest=m.sha256(d)
        if digest in seen:raise ValueError('重复深度数据：'+str(d))
        seen[digest]=str(d)
        with tifffile.TiffFile(d) as f:shape=list(f.series[0].shape)
        with Image.open(n) as im:
            if list(im.size)!=shape[::-1]:raise ValueError('正常两图尺寸不同')
        normals.append({'sample_id':'normal_'+digest[:20],'kind':'normal','group':group,'subgroup':detail,'texture':group+'_'+detail,
            'interference':'unlabelled','depth_path':str(d),'normal_path':str(n),'depth_sha256':digest,'shape_hw':shape,'instances':[],'all_instances':[]})
    for group in ('wide_spacing','narrow_spacing','no_stripes','unknown'):
        rows=sorted([r for r in normals if r['group']==group],key=lambda r:r['sample_id'])
        seed=(20261112+int(hashlib.sha256(group.encode()).hexdigest()[:8],16))%(2**32)
        np.random.default_rng(seed).shuffle(rows);ideal=np.array([.6,.2,.2])*len(rows);counts=np.floor(ideal).astype(int)
        for k in np.argsort(-(ideal-counts),kind='stable')[:len(rows)-counts.sum()]:counts[k]+=1
        start=0
        for split,count in zip(('train','validation','test'),counts):
            for r in rows[start:start+count]:r['split']=split
            start+=count
    records+=normals
    oldpath=PROJECT_ROOT/'outputs'/'step09_双支几何不变证据检测'/'20261117_012746'/'固定数据划分.json'
    if oldpath.is_file():
        old=json.loads(oldpath.read_text(encoding='utf-8'));membership={r['sample_id']:r['split'] for r in records}
        for r in old:
            if membership.get(r['sample_id'])!=r['split']:raise ValueError('与旧论文实验划分冲突：'+r['sample_id'])
    fingerprint=hashlib.sha256(json.dumps([(r['sample_id'],r['depth_sha256'],r['split']) for r in records],sort_keys=True).encode()+ (base/'images.csv').read_bytes()+(base/'instances.csv').read_bytes()).hexdigest()
    return records,audit,fingerprint


def _pf_jobs(records):
    from collections import defaultdict,Counter
    jobs=defaultdict(list);pools=defaultdict(list);counts=Counter();miss=[]
    for r in records:
        if r['kind']=='normal':pools[(r['split'],r['texture'])].append(r)
    for r in records:
        for inst in r['instances']:
            morph=json.loads(inst['morphologies'])[0];pair=inst['instance_id']
            base={'pair_id':pair,'instance_id':pair,'morphology':morph,'source_interference':r['interference'],'source_sample_id':r['sample_id']}
            box=json.loads(inst['bbox_xyxy']);jobs[r['sample_id']].append({**base,'role':'bubble','box':box})
            texture=inst['stripe_pattern']+'_'+inst['surface_detail'];key=(r['split'],texture);pool=pools[key]
            if pool:
                normal=pool[counts[key]%len(pool)];counts[key]+=1
                jobs[normal['sample_id']].append({**base,'role':'normal_matched','box':box,'source_shape_hw':r['shape_hw']})
            else:miss.append({**base,'texture':texture,'split':r['split'],'reason':'该划分无精确纹理正常图，不跨集合或跨纹理配对'})
    return jobs,miss


def _pf_global(z,r,feat):
    result=_pd_global(z,r);bands,traces=_pa_bands(z);trajectory=np.nanmedian(traces,axis=1)
    after=traces-feat['common'][:,None];common_after=np.nanmedian(after,axis=1)
    rms=lambda a:float(np.sqrt(np.nanmean((a-np.nanmedian(a))**2)))
    result.update({'texture':r['texture'],'interference':r['interference'],'common_rms_before':rms(trajectory),
        'common_rms_after':rms(common_after),'common_range_p95p05':_pd_value(trajectory,95)-_pd_value(trajectory,5),
        'motion_estimate_range':_pd_value(feat['common'],95)-_pd_value(feat['common'],5),
        'common_speed_raw_per_px':_pd_value(np.abs(np.diff(trajectory)))/STRIDE,
        'band_energy_before':float(np.nanmean(traces**2)),'band_energy_after':float(np.nanmean(after**2))})
    result['common_rms_reduction']=1-result['common_rms_after']/max(result['common_rms_before'],1e-8)
    for lag in PAPER_COMMON_LAGS:
        q=_pa_deltas(z,bands,lag);med=np.nanmedian(q,axis=1);active=np.abs(med)>PATTERN_NOISE_FLOOR
        result[f'synchrony_lag{lag*STRIDE}']=_pd_value(np.mean(np.sign(q[active])==np.sign(med[active,None]),axis=1)) if active.any() else None
        result[f'active_fraction_lag{lag*STRIDE}']=float(active.mean())
    result['synchrony_multilag']=_pd_value([result[f'synchrony_lag{l*STRIDE}'] if result[f'synchrony_lag{l*STRIDE}'] is not None else np.nan for l in PAPER_COMMON_LAGS])
    return result,traces,after


def _pf_curve(x,box,blocked=None):
    """固定核心/同行参照；幅值为框内90分位减框外中位，非绝对真实高度。"""
    x0,y0,x1,y1=_pd_box(box,x.shape);bw=x1-x0;bh=y1-y0;ya=max(0,y0-max(8,bh));yb=min(len(x),y1+max(8,bh))
    left=max(0,x0-bw);right=min(x.shape[1],x1+bw);guard=max(1,int(bw*.1));ref=np.zeros(x.shape[1],bool)
    ref[left:max(0,x0-guard)]=True;ref[min(x.shape[1],x1+guard):right]=True
    a=x[ya:yb,ref].copy()
    if blocked is not None:a[blocked[ya:yb][:,ref]]=np.nan
    core=np.nanmedian(x[ya:yb,x0+int(.2*bw):max(x0+int(.2*bw)+1,x1-int(.2*bw))],axis=1)
    side=np.nanmedian(a,axis=1) if a.shape[1] else np.full(len(core),np.nan)
    inside=(np.arange(ya,yb)>=y0)&(np.arange(ya,yb)<y1);diff=core-side
    baseline=_pd_value(diff[~inside]);vertical_base=_pd_value(core[~inside])
    contrast=None if baseline is None or _pd_value(diff[inside],90) is None else _pd_value(diff[inside],90)-baseline
    vertical=None if vertical_base is None or _pd_value(core[inside],90) is None else _pd_value(core[inside],90)-vertical_base
    return contrast,vertical,core,side,diff,inside


def _pf_firstpass(records,jobs,scratch):
    globals0=[];regions=[];computed=[];skipped=[]
    for idx,r in enumerate(records,1):
        print(f'全库模式与补偿 {idx}/{len(records)} {Path(r["depth_path"]).name}',flush=True)
        cache=scratch/r['sample_id'];cache.mkdir(exist_ok=True);saved=cache/'analysis.json'
        row,feat=compute_record(r);computed.append(row)
        if saved.is_file():
            item=json.loads(saved.read_text(encoding='utf-8'));globals0.append(item['global']);regions+=item['regions'];skipped+=item['skipped'];continue
        z,shape=read(r['depth_path']);x,maps,noise,distance=_pd_maps(z);g,traces,after=_pf_global(z,r,feat)
        np.savez_compressed(cache/'bands.npz',before=traces,after=after,common=feat['common'])
        blocked=np.zeros(z.shape,bool)
        for inst in r['all_instances']:
            x0,y0,x1,y1=_pd_box(json.loads(inst['bbox_xyxy']),z.shape);blocked[y0:y1,x0:x1]=True
        local=list(jobs[r['sample_id']]);rng=np.random.default_rng(PAPER_SEED+idx)
        if r['kind']=='normal':
            peak=np.max(np.nan_to_num(maps,nan=-np.inf),axis=0)
            mask=np.isfinite(x)&(distance*STRIDE<PATTERN_EDGE_WIDTH_PX)&(distance>=2)
            for role in ('normal_edge_hard','normal_interior'):
                candidates=np.flatnonzero(mask if role=='normal_edge_hard' else (distance*STRIDE>=PATTERN_EDGE_WIDTH_PX))
                if not len(candidates):continue
                flat=int(candidates[np.argmax(peak.ravel()[candidates])]) if role=='normal_edge_hard' else int(rng.choice(candidates))
                yy,xx=np.unravel_index(flat,x.shape);half=PATTERN_EDGE_BOX_PX//(2*STRIDE)
                box=[max(0,xx-half)*STRIDE,max(0,yy-half)*STRIDE,min(x.shape[1],xx+half)*STRIDE,min(len(x),yy+half)*STRIDE]
                local.append({'pair_id':r['sample_id']+'_'+role,'instance_id':'','source_sample_id':r['sample_id'],'morphology':'','source_interference':'unlabelled','role':role,'box':box})
        localrows=[];localskip=[]
        for job in local:
            box=list(job['box'])
            if job['role']=='normal_matched':
                bw=box[2]-box[0];bh=box[3]-box[1];sourcew=job['source_shape_hw'][1];cx=(box[0]+box[2])/2/sourcew*shape[1]
                if bw>=shape[1] or bh>=shape[0]:
                    localskip.append({'pair_id':job['pair_id'],'sample_id':r['sample_id'],'reason':'正常图尺寸不足'});continue
                bx=int(np.clip(cx-bw/2,0,shape[1]-bw));found=False
                for by in rng.permutation(np.linspace(0,shape[0]-bh,30).astype(int)):
                    test=[bx,int(by),bx+bw,int(by)+bh];a,b,c,d=_pd_box(test,x.shape)
                    if np.isfinite(x[b:d,a:c]).mean()>=PATTERN_MIN_ROI_VALID:box=test;found=True;break
                if not found:
                    localskip.append({'pair_id':job['pair_id'],'sample_id':r['sample_id'],'reason':'同相对列位置有效支持不足'});continue
            block=blocked if job['role']=='bubble' else None
            metrics,payload=_pd_roi(x,maps,noise,distance,box,block)
            if metrics is None:continue
            before,vertical0,core,side,diff,inside=_pf_curve(x,box,block)
            aftercontrast,vertical1,core1,side1,_,_=_pf_curve(x-feat['common'][:,None],box,block)
            rr={**metrics,**{k:v for k,v in job.items() if k not in ('box','source_shape_hw')},'sample_id':r['sample_id'],'name':Path(r['depth_path']).name,
                'depth_path':r['depth_path'],'split':r['split'],'texture':r['texture'],'image_interference':r['interference'],
                'contrast_before':before,'contrast_after':aftercontrast,'contrast_absolute_change':None if before is None or aftercontrast is None else abs(aftercontrast-before),
                'vertical_amplitude_before':vertical0,'vertical_amplitude_after':vertical1,
                'region_type':('edge_bubble' if (metrics['edge_distance_p10_px'] or 0)<PATTERN_EDGE_WIDTH_PX else 'interior_bubble') if job['role']=='bubble' else job['role']}
            if payload is not None:
                payload['core_after']=core1;payload['background_after']=side1
                np.savez_compressed(cache/(job['pair_id']+'_'+job['role']+'.npz'),**payload)
            localrows.append(rr)
        json_write(saved,_pf_clean({'global':g,'regions':localrows,'skipped':localskip}))
        globals0.append(g);regions+=localrows;skipped+=localskip
    return computed,globals0,regions,skipped


def _pf_enhance(rows,regions,scratch,out):
    from collections import defaultdict
    modelpath=out/'全纹理增强门控模型.joblib'
    if modelpath.is_file():bundle=joblib.load(modelpath)
    else:
        models,training_info=create_models(rows);model=models[PAPER_ENHANCEMENT_MODEL]
        validation=[r for r in rows if r['split']=='validation'];scores=score_rows(validation,model)
        best,curve=select_threshold(validation,scores,np.r_[np.arange(.05,1.,.025),1.000001],NORMAL_ALERT_BUDGET_BALANCED)
        bundle={'model':model,'threshold':float(best['threshold']),'training':training_info,'validation_selection':best,'core_fingerprint':CORE_FINGERPRINT}
        joblib.dump(bundle,modelpath);_pf_csv(out/'表_门控验证阈值记录.csv',curve)
    print('冻结增强门控阈值',bundle['threshold'],'训练候选',bundle['training'],flush=True)
    byimage=defaultdict(list)
    for r in regions:byimage[r['sample_id']].append(r)
    regionout=[];imageout=[];sweep=[]
    for idx,r in enumerate(rows,1):
        print(f'全库受限增强 {idx}/{len(rows)} {Path(r["depth_path"]).name}',flush=True)
        saved=scratch/r['sample_id']/'enhancement.json'
        if saved.is_file():
            item=json.loads(saved.read_text(encoding='utf-8'));regionout+=item['regions'];imageout+=item['images'];sweep+=item['sweep'];continue
        _,feat=compute_record(r);scores=score_rows([r],bundle['model'])[0]
        gate,increment=enhancement_maps(feat,r['predictions'],scores,bundle['threshold'])
        evidence=np.nan_to_num(np.maximum(feat['amplitude'],0),nan=0);base=feat['residual'];valid=np.isfinite(base)
        blocked=np.zeros(base.shape,bool)
        for inst in r['all_instances']:
            x0,y0,x1,y1=_pd_box(json.loads(inst['bbox_xyxy']),base.shape);blocked[y0:y1,x0:x1]=True
        rr=[];ii=[];ss=[]
        for gain in PAPER_GAIN_SWEEP:
            for method,multiplier in [('ungated',1.),('limited',gate)]:
                inc=np.minimum(gain*multiplier*evidence,ENHANCEMENT_MAX_INCREMENT);inc[~valid]=0
                for role,mask in [('all',valid),('interior',valid&(feat['distance']*STRIDE>=PATTERN_EDGE_WIDTH_PX)),('edge',valid&(feat['distance']*STRIDE<PATTERN_EDGE_WIDTH_PX))]:
                    if r['kind']!='normal' and role!='all':continue
                    vals=inc[mask]
                    if not len(vals):continue
                    ss.append({'sample_id':r['sample_id'],'kind':r['kind'],'split':r['split'],'texture':r['texture'],'interference':r['interference'],
                        'gain':gain,'method':method,'region':role,'increment_mean':float(np.mean(vals)),'increment_p99':_pd_value(vals,99),'enhanced_fraction':float(np.mean(vals>PAPER_INCREMENT_EPS))})
                for reg in byimage[r['sample_id']]:
                    box=json.loads(reg['bbox_xyxy']);block=blocked if reg['role']=='bubble' else None
                    c0,v0,*_=_pf_curve(base,box,block);c1,v1,*_=_pf_curve(base+inc,box,block)
                    x0,y0,x1,y1=_pd_box(box,base.shape);vals=inc[y0:y1,x0:x1][valid[y0:y1,x0:x1]]
                    item={**reg,'method':method,'gain':gain,'enhance_contrast_before':c0,'enhance_contrast_after':c1,
                        'contrast_gain':None if c0 is None or c1 is None else c1-c0,
                        'roi_increment_mean':float(np.mean(vals)) if len(vals) else None,'roi_increment_p90':_pd_value(vals,90),
                        'roi_enhanced_fraction':float(np.mean(vals>PAPER_INCREMENT_EPS)) if len(vals) else None}
                    if np.isclose(gain,ENHANCEMENT_GAIN):rr.append(item)
                    if reg['role']=='bubble':ss.append({'sample_id':r['sample_id'],'kind':'bubble_roi','split':r['split'],'texture':r['texture'],'interference':r['interference'],'gain':gain,'method':method,'region':reg['morphology'],'contrast_gain':item['contrast_gain'],'instance_id':reg['instance_id']})
        for reg in byimage[r['sample_id']]:
            if reg['role']!='bubble':continue
            p=scratch/r['sample_id']/(reg['pair_id']+'_bubble.npz')
            with np.load(p) as a:payload={k:a[k] for k in a.files}
            xa,xb,yb,ya=(payload['extent']/STRIDE).astype(int);sel=np.s_[ya:yb,xa:xb]
            payload.update({'compensated_patch':base[sel],'limited_patch':(base+increment)[sel],
                'ungated_patch':(base+np.minimum(ENHANCEMENT_GAIN*evidence,ENHANCEMENT_MAX_INCREMENT))[sel],
                'increment_patch':increment[sel]})
            np.savez_compressed(p,**payload)
        json_write(saved,_pf_clean({'regions':rr,'images':ii,'sweep':ss}));regionout+=rr;imageout+=ii;sweep+=ss
    return regionout,sweep,bundle


def _pf_inject(records,scratch):
    """F(Z)=Z-a_Z（仅减共同项）；F(Z+D+m)-F(Z)对比已知D，不包含静态基形去除或增强。"""
    saved=scratch/'injections_v3_calibrated_fwhm.json'
    if saved.is_file():return json.loads(saved.read_text(encoding='utf-8'))
    normals=sorted([r for r in records if r['kind']=='normal' and r['split']=='validation'],key=lambda r:(r['texture'],r['sample_id']))
    chosen=[]
    for texture in sorted({r['texture'] for r in normals}):
        pool=[r for r in normals if r['texture']==texture]
        chosen.extend(pool[:PAPER_INJECTION_NORMALS_PER_TEXTURE])
    rows=[]
    # 不同形态不能沿用高斯2.355系数：先在无量纲形状上校准过峰横截线的实际半高全宽。
    def shape_function(ex,ey,morph):
        if morph=='pointed':return np.exp(-np.sqrt(ex**2+ey**2))
        if morph=='irregular':return np.exp(-.5*(ex**2+ey**2))+.6*np.exp(-.5*((ex-.8)**2/1.3+(ey-1.1)**2/.6))
        return np.exp(-.5*(ex**2+ey**2))
    factors={};u=np.linspace(-6,6,2401);v=np.linspace(-4,4,801)[:,None]
    for morph in PAPER_MORPHOLOGIES:
        template=shape_function(u[None,:],v,morph);peakrow=np.unravel_index(np.argmax(template),template.shape)[0]
        line=template[peakrow];ids=np.flatnonzero(line>=line.max()/2);factors[morph]=float(u[ids[-1]]-u[ids[0]])
    for r in chosen:
        z,_=read(r['depth_path']);_,_,a0,_,_=compensate(z);h,w=z.shape;yy,xx=np.mgrid[:h,:w]
        columns=np.flatnonzero(np.mean(np.isfinite(z),axis=0)>.9);width=len(columns);cx=float(np.median(columns));cy=h*.5
        for morph in PAPER_MORPHOLOGIES:
            for fraction in PAPER_INJECTION_WIDTHS:
                sx=width*fraction/factors[morph];sy={'oval':24,'broad_shallow':48,'irregular':32,'pointed':16}[morph]
                amp=1. if morph=='broad_shallow' else 4.
                ex=(xx-cx)/sx;ey=(yy-cy)/sy
                d=shape_function(ex,ey,morph);d*=amp/float(d.max())
                peakrow=np.unravel_index(np.argmax(d),d.shape)[0];ids=np.flatnonzero(d[peakrow]>=d.max()/2)
                actual_width=(ids[-1]-ids[0])/width
                roi=(np.abs(ex)<2)&(np.abs(ey)<2)&np.isfinite(z);outside=(np.abs(ey)>4)&np.isfinite(z)
                for motionlevel,motionamp,period in [('small_slow',3.,300.),('large_fast',12.,75.)]:
                    print('已知真值注入',r['texture'],morph,fraction,motionlevel,flush=True)
                    wave=motionamp*(np.sin(np.arange(h)*2*np.pi/period)+.3*np.sin(np.arange(h)*2*np.pi/(period/3.7)))
                    _,_,a1,_,_=compensate((z+d+wave[:,None]).astype('f'))
                    recovered=d+wave[:,None]-(a1-a0)[:,None];offset=float(np.nanmedian(recovered[outside]));recovered-=offset
                    error=recovered-d;peak=(np.abs(ex)<.3)&(np.abs(ey)<.3)&np.isfinite(z)
                    waveerror=a1-a0-wave;waveerror-=np.nanmedian(waveerror)
                    rows.append({'sample_id':r['sample_id'],'split':r['split'],'texture':r['texture'],'morphology':morph,
                        'width_fraction_fwhm':fraction,'actual_width_fraction_fwhm':float(actual_width),'shape_fwhm_factor':factors[morph],
                        'motion':motionlevel,'motion_amplitude':motionamp,'period_grid':period,'defect_amplitude':amp,
                        'motion_rmse_raw':float(np.sqrt(np.nanmean(waveerror**2))),
                        'peak_retention':float(np.nanmedian(recovered[peak])/np.nanmedian(d[peak])),
                        'shape_nrmse':float(np.sqrt(np.mean(error[roi]**2))/amp),'outside_rms_raw':float(np.sqrt(np.nanmean(recovered[outside]**2)))})
        # 纯共同运动校验，和含气泡的耦合误差分开。
        wave=6*np.sin(np.arange(h)*2*np.pi/140);_,_,a1,_,_=compensate((z+wave[:,None]).astype('f'))
        err=a1-a0-wave;err-=np.nanmedian(err)
        rows.append({'sample_id':r['sample_id'],'split':r['split'],'texture':r['texture'],'morphology':'none','width_fraction_fwhm':0.,
            'motion':'pure_motion','motion_rmse_raw':float(np.sqrt(np.nanmean(err**2)))})
    json_write(saved,_pf_clean(rows));return rows


def _pf_compute(out=None):
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    records,audit,fingerprint=_pf_load();jobs,unpaired=_pf_jobs(records)
    if out is None:out=PAPER_OUTPUT/datetime.now().strftime('%Y%m%d_%H%M%S')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    relevant={k:v for k,v in editable_parameters().items() if (k.startswith(('PAPER_','PATTERN_','ANALYSIS_','ENHANCEMENT_','TREE_','NORMAL_ALERT_')) or k in ('RANDOM_SEED','MATCH_IOU')) and not k.startswith(('PAPER_RENDER','PAPER_ONLY','PAPER_TRACE','PAPER_CONTEXT','PAPER_FIG09'))
              and not k.endswith(('OUTPUT','DIR','DPI')) and k not in ('PAPER_RESUME_DIR',)}
    existing=out/'实验协议与参数.json'
    if existing.is_file():
        previous=json.loads(existing.read_text(encoding='utf-8'))
        changed=[k for k,v in relevant.items() if json.dumps(previous['parameters'].get(k),sort_keys=True)!=json.dumps(v,sort_keys=True)]
        if previous['dataset_fingerprint']!=fingerprint or previous['core_fingerprint']!=CORE_FINGERPRINT or changed:
            raise ValueError('续跑目录的数据或参数与本次不同，请将PAPER_RESUME_DIR设为None建立新实验。变化参数：'+','.join(changed))
    source=''.join(inspect.getsource(f) for f in (_pf_jobs,_pf_firstpass,_pf_global,_pf_curve,_pf_enhance,_pf_inject,_pd_maps,_pd_roi,_pd_global,_pa_bands,_pa_deltas,training,create_models))
    signature=fingerprint+PAPER_VERSION+CORE_FINGERPRINT+json.dumps(relevant,sort_keys=True)+source
    scratch=Path(tempfile.gettempdir())/'tire_paper_full'/hashlib.sha256(signature.encode()).hexdigest()[:20]
    scratch.mkdir(parents=True,exist_ok=True)
    json_write(out/'固定数据划分.json',_pf_clean(records));_pf_csv(out/'全部标注纳入审核.csv',audit)
    print('正式输出',out,'临时缓存',scratch,'图像数',len(records),flush=True)
    rows,globalrows,regions,skipped=_pf_firstpass(records,jobs,scratch)
    _pf_csv(out/'逐图共同模式与补偿.csv',globalrows);_pf_csv(out/'逐区域模式与几何变化.csv',regions)
    _pf_csv(out/'未完成正常配对.csv',unpaired+skipped)
    enh,sweep,bundle=_pf_enhance(rows,regions,scratch,out)
    _pf_csv(out/'逐区域增强测量.csv',enh);_pf_csv(out/'逐图及实例增益扫描.csv',sweep)
    injections=_pf_inject(records,scratch);_pf_csv(out/'已知真值注入逐例结果.csv',injections)
    pack={'out':str(out),'scratch':str(scratch),'records':records,'audit':audit,'fingerprint':fingerprint,'globals':globalrows,
        'regions':regions,'enhancement':enh,'sweep':sweep,'injections':injections,'unpaired':unpaired+skipped,
        'model_info':{k:v for k,v in bundle.items() if k!='model'}}
    json_write(scratch/'complete_measurements.json',_pf_clean(pack))
    json_write(out/'实验协议与参数.json',_pf_clean({'dataset_fingerprint':fingerprint,'core_fingerprint':CORE_FINGERPRINT,'parameters':editable_parameters(),
        'measurements_cache':str(scratch/'complete_measurements.json'),'sections':['4.1','4.2','4.3','4.4'],
        'protocol':'全图描述统计不是新增盲测；学习评分器只在train拟合、validation选阈值；旧样本集合不变；正常配对不跨纹理及集合；法向不参与计算；深度单位未标定。',
        'scope':'全纹理150张标注图参与图级分析；四类形态参与实例分析；条状/未知/模型边界标注只用于排除背景污染；正常图无人为干扰等级。',
        'enhancement_control':'ungated使用相同多尺度证据、增益与上限，仅取消最终候选/可靠度门控；底层证据本身仍含支持度筛选。',
        'injection':'每种实际存在的正常纹理选前2张验证图；差分恢复 F(Z+D+m)-F(Z) 与D比较；合成形态不等于真实气泡真值。'}))
    print('数值计算完成',out,flush=True)
    return pack


def paper_full_run():
    pack=_pf_compute(PAPER_RESUME_DIR)
    _pf_report_english(pack,Path(pack['out'])/'英文图表修订')
    return Path(pack['out'])



def _pf_report(pack):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from collections import Counter
    out=Path(pack['out']);scratch=Path(pack['scratch']);figdir=out/'图';tabdir=out/'表'
    # 同向比例存在天花板，增加连续幅度失配统计；从原始中心化带轨迹计算，不用补偿结果。
    for row in pack['globals']:
        with np.load(scratch/row['sample_id']/'bands.npz') as f:tr=f['before']
        disagreements=[]
        for lag in PAPER_COMMON_LAGS:
            q=tr[lag:]-tr[:-lag];common=np.nanmedian(q,axis=1,keepdims=True)
            value=float(np.sqrt(np.nanmean((q-common)**2))/max(np.sqrt(np.nanmean(common**2)),PATTERN_NOISE_FLOOR))
            row[f'band_amplitude_disagreement_lag{lag*STRIDE}']=value;disagreements.append(value)
        row['band_amplitude_disagreement']=float(np.median(disagreements))
    _pf_csv(out/'逐图共同模式与补偿.csv',pack['globals'])
    figdir.mkdir(exist_ok=True);tabdir.mkdir(exist_ok=True);preview=scratch/'figure_previews';preview.mkdir(exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
        'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'grid.alpha':.2,
        'savefig.facecolor':'white','pdf.fonttype':42,'figure.constrained_layout.use':True})
    colors=['#2878A5','#D9862D','#39988A','#A6679B'];blue,orange,green,purple=colors
    morphs=list(PAPER_MORPHOLOGIES);mnames={'oval':'椭圆','broad_shallow':'轻突起','irregular':'不规则','pointed':'尖凸'}
    levels=['low','medium','high','uncertain'];lnames={'low':'干扰小','medium':'干扰中','high':'干扰大','uncertain':'等级不确定','unlabelled':'正常未分级'}
    texnames={'wide_spacing_clean':'大条纹·干净','wide_spacing_h_mark':'大条纹·H字符','wide_spacing_fine_texture':'大条纹·底纹',
        'narrow_spacing_clean':'小条纹·干净','narrow_spacing_h_mark':'小条纹·H字符','narrow_spacing_fine_texture':'小条纹·底纹',
        'no_stripes_clean':'无条纹·干净','no_stripes_fine_texture':'无条纹·底纹','unknown_unknown':'纹理不一致/未知'}
    G=pd.DataFrame(pack['globals']);R=pd.DataFrame(pack['regions']);E=pd.DataFrame(pack['enhancement']);S=pd.DataFrame(pack['sweep']);J=pd.DataFrame(pack['injections'])
    D=G[G.kind=='defect'];B=R[R.role=='bubble'];N=R[R.role=='normal_matched']
    records={r['sample_id']:r for r in pack['records']};figures=[];tables=[];examplelist=[]
    def table(name,frame,meaning):
        path=tabdir/(name+'.csv');frame.to_csv(path,index=False,encoding='utf-8-sig')
        tables.append({'name':name,'file':'表/'+path.name,'meaning':meaning,'html':frame.round(4).to_html(index=False,escape=True,na_rep='—')})
    def save(fig,name,meaning):
        fig.savefig(preview/(name+'.png'),dpi=140,bbox_inches='tight',pad_inches=.05)
        fig.savefig(figdir/(name+'.png'),dpi=max(900,PAPER_DPI),bbox_inches='tight',pad_inches=.05)
        fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
        plt.close(fig);figures.append({'name':name,'file':'图/'+name+'.png','pdf':'图/'+name+'.pdf','meaning':meaning})
        print(f'已输出{max(900,PAPER_DPI)}dpi图',name,flush=True)
    def numeric(frame,col):return pd.to_numeric(frame[col],errors='coerce').dropna().to_numpy(float)
    def aggregate(frame,groups,metrics,cluster='sample_id'):
        if 'split' in groups:frame=pd.concat([frame,frame.assign(split='all_descriptive')],ignore_index=True)
        answer=[];rng=np.random.default_rng(PAPER_SEED)
        for key,sub in frame.groupby(groups,dropna=False,sort=False):
            if not isinstance(key,tuple):key=(key,)
            base=dict(zip(groups,key));base.update(n_regions=len(sub),n_images=sub[cluster].nunique())
            for metric in metrics:
                a=pd.to_numeric(sub[metric],errors='coerce');valid=sub.assign(_value=a).dropna(subset=['_value'])
                vals=valid._value.to_numpy();imagevals=valid.groupby(cluster)._value.median().to_numpy()
                row={**base,'metric':metric,'n_valid':len(vals),'n_valid_images':len(imagevals)}
                if len(vals):row.update(median=float(np.median(vals)),q25=float(np.quantile(vals,.25)),q75=float(np.quantile(vals,.75)))
                if len(imagevals):
                    bootstrap=np.median(rng.choice(imagevals,size=(PAPER_BOOTSTRAPS,len(imagevals)),replace=True),axis=1)
                    row.update(image_median=float(np.median(imagevals)),image_median_ci_low=float(np.quantile(bootstrap,.025)),image_median_ci_high=float(np.quantile(bootstrap,.975)))
                answer.append(row)
        return pd.DataFrame(answer)
    def dotbox(ax,frame,group,col,keys,names,ylabel,palette=colors,symlog=False):
        rng=np.random.default_rng(PAPER_SEED);data=[numeric(frame[frame[group]==k],col) for k in keys]
        for i,vals in enumerate(data):
            if not len(vals):continue
            bp=ax.boxplot([vals],positions=[i],widths=.48,showfliers=False,patch_artist=True,medianprops={'color':'#172B3A','linewidth':1.2},whiskerprops={'color':'#8794A0'},capprops={'color':'#8794A0'})
            bp['boxes'][0].set(facecolor=palette[i%len(palette)],alpha=.25,edgecolor=palette[i%len(palette)])
            ax.scatter(i+rng.uniform(-.16,.16,len(vals)),vals,s=6,alpha=.5,color=palette[i%len(palette)],edgecolors='none')
        ax.set_xticks(range(len(keys)),[f'{names[k]}\nn={len(v)}' for k,v in zip(keys,data)]);ax.set_ylabel(ylabel);ax.grid(axis='y')
        if symlog:ax.set_yscale('symlog',linthresh=.1)
    def payload(r):
        with np.load(scratch/r['sample_id']/(r['pair_id']+'_'+r['role']+'.npz')) as f:return {k:f[k] for k in f.files}
    def select_example(morph):
        sub=B[(B.morphology==morph)&B.diagnostic_usable.astype(bool)].dropna(subset=['paired_contrast_raw'])
        if sub.empty:sub=B[B.morphology==morph].dropna(subset=['paired_contrast_raw'])
        median=sub.paired_contrast_raw.median();idx=(sub.paired_contrast_raw-median).abs().sort_values(kind='stable').index[0]
        r=sub.loc[idx].to_dict();examplelist.append({'figure':'形态示例','selection':'该形态可靠参照样本的局部高差中位例','sample_id':r['sample_id'],'instance_id':r['instance_id'],'morphology':morph,'depth_path':r['depth_path'],'bbox_xyxy':r['bbox_xyxy']});return r
    examples=[select_example(m) for m in morphs]
    inventory=[]
    for r in pack['records']:inventory.append({'sample_id':r['sample_id'],'kind':r['kind'],'split':r['split'],'texture':r['texture'],'interference':r['interference'],'target_instances':len(r['instances']),'all_instances':len(r['all_instances'])})
    I=pd.DataFrame(inventory)
    table('表01_数据构成与划分',I.groupby(['kind','texture','split','interference'],dropna=False).agg(images=('sample_id','nunique'),target_instances=('target_instances','sum'),all_instances=('all_instances','sum')).reset_index(),'图像与实例为不同统计单位；正常图未人工分干扰等级。')
    table('表02_形态与干扰交叉数量',pd.crosstab(B.morphology,B.image_interference).reindex(morphs).reset_index(),'同图多个实例可有不同形态，干扰等级统一取图像表；条状和未填不进入四类统计。')
    protocol=[('分析网格','4×4块中位数；原始图不修改'),('坐标','行=扫描方向，列=胎宽方向；深度单位为设备原始单位'),('共同变化','24带；逐列中心化；5个差分间距；每图独立幅值、相位'),
        ('正常区域配对','同集合、精确纹理、相同框大小与相对列位置；固定随机行，不按响应挑选'),('正常边缘困难样本','每张正常图选边缘带最大多尺度响应；用于压力诊断，非随机边缘总体'),
        ('统计','图级指标每图一个值；实例统计另报母图数；区间为先按母图取中位后重采样1000次'),('分层','全库描述统计；validation冻结候选阈值；test仅报告，不据其调参'),
        ('增强对照','相同证据/增益/上限，取消最终门控；底层支持度筛选保持不变'),('几何真值','真实图无去运动真值；同行高差检查与合成形状注入分开报告'),
        ('范围','仅4.1—4.4；不等同下游检测性能验证'),('分辨率','所有正式PNG≥900dpi，附PDF；图像数据仍为4×4分析网格')]
    table('表03_实验协议与指标口径',pd.DataFrame(protocol,columns=['项目','说明']),'论文复现与结论边界。')
    fig,axes=plt.subplots(1,3,figsize=(9.4,3.2),gridspec_kw={'width_ratios':[1.5,1,1]})
    count=I.groupby(['texture','kind']).size().unstack(fill_value=0);count=count.reindex(sorted(count.index))
    ypos=np.arange(len(count));axes[0].barh(ypos-.17,count.get('defect',0),height=.32,color=blue,label='缺陷图');axes[0].barh(ypos+.17,count.get('normal',0),height=.32,color=orange,label='正常图')
    axes[0].set_yticks(ypos,[texnames.get(t,t) for t in count.index]);axes[0].set_xlabel('图像数');axes[0].legend(frameon=False,ncol=2,fontsize=7);axes[0].set_title('(a) 全纹理纳入')
    vals=[int((D.interference==k).sum()) for k in levels];axes[1].bar(range(4),vals,color=colors);axes[1].set_xticks(range(4),['小','中','大','不确定']);axes[1].set_xlabel('人工共同变化干扰等级');axes[1].set_ylabel('缺陷图数');axes[1].set_title('(b) 图像级分组')
    vals2=[int((B.morphology==k).sum()) for k in morphs];axes[2].bar(range(4),vals2,color=colors);axes[2].set_xticks(range(4),[mnames[k] for k in morphs]);axes[2].set_ylabel('目标实例数');axes[2].set_title('(c) 实例级分组')
    for ax,vs in [(axes[1],vals),(axes[2],vals2)]:
        for i,v in enumerate(vs):ax.text(i,v+.8,str(v),ha='center',fontsize=8)
        ax.margins(y=.15)
    save(fig,'图01_全库构成','4.1：展示全纹理覆盖、干扰与形态样本量；样本不均衡在分析中显式保留。')
    globalmetrics=['common_range_p95p05','common_speed_raw_per_px','pc1_energy','pc1_constant_cosine','synchrony_multilag','band_amplitude_disagreement','common_rms_reduction']
    table('表04_共同模式按干扰及划分',aggregate(D,['split','interference'],globalmetrics),'检验共同性、同步性与幅值速度的区别；不预设同步性随人工等级单调上升。')
    table('表05_共同模式按纹理',aggregate(G,['kind','texture'],globalmetrics),'排查纹理混杂及正常图同样存在共同模式的情况。')
    fig,axes=plt.subplots(2,3,figsize=(9.4,5.1))
    cols=['common_range_p95p05','common_speed_raw_per_px','pc1_energy','pc1_constant_cosine','synchrony_multilag','band_amplitude_disagreement']
    labels=['共同轨迹95–5分位差 / 原始单位','相邻行变化中位数 / 原始单位每像素','第一主成分能量占比','第一载荷与常数方向余弦','多间距同向比例','带间变化幅度失配 / 共同变化RMS']
    for ax,c,l in zip(axes.flat,cols,labels):dotbox(ax,D,'interference',c,levels,lnames,l,symlog=c in cols[:2])
    save(fig,'图02_干扰等级与共同模式','4.2：每点一张缺陷图；幅度/速度描述扰动强弱，载荷/同步性检验广域共同性。等级不确定单列。')
    fig,axes=plt.subplots(3,2,figsize=(9.4,5.5),gridspec_kw={'width_ratios':[2,1]})
    for row,level in enumerate(levels[:3]):
        sub=D[D.interference==level];idx=(sub.common_rms_before-sub.common_rms_before.median()).abs().idxmin();r=sub.loc[idx]
        with np.load(scratch/r.sample_id/'bands.npz') as f:tr=f['before']
        t=np.arange(len(tr))*STRIDE
        axes[row,0].plot(t,tr[:,::3],lw=.55,alpha=.75);axes[row,0].set_ylabel(lnames[level]+'\n中心化深度');axes[row,0].set_xlabel('扫描行号 / 像素');axes[row,0].grid()
        axes[row,0].set_title(r['name'],fontsize=7)
        metrics=[f'band_amplitude_disagreement_lag{l*STRIDE}' for l in PAPER_COMMON_LAGS]
        for j,l in enumerate(PAPER_COMMON_LAGS):
            v=numeric(sub,metrics[j]);axes[row,1].errorbar(l*STRIDE,np.median(v),yerr=[[np.median(v)-np.quantile(v,.25)],[np.quantile(v,.75)-np.median(v)]],fmt='o',color=colors[row],capsize=3)
        axes[row,1].set_xscale('log');axes[row,1].set_xlabel('扫描差分间距 / 像素');axes[row,1].set_ylabel('跨带幅度失配 / 共同变化RMS');axes[row,1].grid(alpha=.2)
        examplelist.append({'figure':'共同轨迹','sample_id':r.sample_id,'selection':'各等级共同RMS中位例','interference':level})
    save(fig,'图03_跨胎宽轨迹与多间距同步','4.2：8条代表轨迹仅为24带的显示子集；不同等级各取共同RMS中位例，不强行对齐相位。右列为带间幅度失配中位数与四分位，越低越一致，用于补充已接近1的同向比例。')
    paired=B.merge(N,on='pair_id',suffixes=('_bubble','_normal'));paired['contrast_difference']=paired.paired_contrast_raw_bubble-paired.paired_contrast_raw_normal
    paired['response_difference']=paired.multiscale_response_raw_bubble-paired.multiscale_response_raw_normal
    paired['morphology']=paired.morphology_bubble;paired['sample_id']=paired.sample_id_bubble;paired['split']=paired.split_bubble
    paired['both_usable']=paired.diagnostic_usable_bubble.astype(bool)&paired.diagnostic_usable_normal.astype(bool)
    table('表06_气泡正常配对逐例',paired,'严格精确纹理配对；主高差比较使用双方参照可靠的配对。相同正常图可能承接多个框，不能把配对数当独立正常图数。')
    table('表07_局部模式按形态',aggregate(B,['split','morphology'],['paired_contrast_raw','multiscale_response_raw','positive_scale_count','side_valid_fraction','rise_then_fall_fraction']),'含参照不足的完整清单，缺失值不填零。')
    pairsummary=[]
    for (split,morph),sub in pd.concat([paired,paired.assign(split='all_descriptive')],ignore_index=True).groupby(['split','morphology']):
        usable=sub[sub.both_usable]
        pairsummary.append({'split':split,'morphology':morph,'all_pairs':len(sub),'reliable_pairs':len(usable),
            'defect_mother_images':usable.sample_id_bubble.nunique(),'normal_mother_images':usable.sample_id_normal.nunique(),
            'bubble_contrast_median':usable.paired_contrast_raw_bubble.median(),'normal_contrast_median':usable.paired_contrast_raw_normal.median(),
            'paired_difference_median':usable.contrast_difference.median(),'positive_difference_fraction':(usable.contrast_difference>0).mean()})
    table('表07b_可靠配对按形态及划分',pd.DataFrame(pairsummary),'同时显示缺陷和正常母图数量；重复使用的正常母图不视为独立新样本。')
    fig,axes=plt.subplots(4,3,figsize=(9.4,8.1),gridspec_kw={'width_ratios':[1,1.2,1.2]})
    for i,r in enumerate(examples):
        p=payload(r);lim=np.nanpercentile(np.abs(p['patch']),95)
        im=axes[i,0].imshow(p['patch'],cmap='RdBu_r',vmin=-lim,vmax=lim,extent=p['extent'],aspect='auto')
        fig.colorbar(im,ax=axes[i,0],fraction=.045,pad=.02,label='原始单位')
        box=p['box'];axes[i,0].add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,edgecolor='#222222',lw=.8))
        axes[i,0].set_title(mnames[r['morphology']]+'：列中心化深度');axes[i,0].set_xlabel('胎宽列 / 像素');axes[i,0].set_ylabel('扫描行 / 像素')
        axes[i,1].plot(p['rows'],p['core'],color=orange,label='框内核心');axes[i,1].plot(p['rows'],p['background'],color=blue,label='同行邻近背景');axes[i,1].set_ylabel('中心化深度 / 原始单位')
        axes[i,2].plot(p['rows'],p['difference'],color=green);axes[i,2].axhline(0,color='#999999',lw=.6);axes[i,2].set_ylabel('核心−同行背景 / 原始单位')
        for ax in axes[i,1:]:ax.axvspan(box[1],box[3],color=orange,alpha=.12);ax.set_xlabel('扫描行 / 像素');ax.grid()
        axes[i,1].legend(frameon=False,fontsize=6,ncol=2);axes[i,2].set_title('局部额外高差 '+f'{r["paired_contrast_raw"]:.2f}')
    save(fig,'图04_四类气泡与同行背景剖面','4.2：各形态按局部高差中位数选例；橙色背景是人工框的扫描范围。示例不能代替全量统计。')
    fig,axes=plt.subplots(2,2,figsize=(9.4,5.5))
    validpaired=paired[paired.both_usable];dotbox(axes[0,0],validpaired,'morphology','contrast_difference',morphs,mnames,'气泡高差−配对正常高差 / 原始单位',symlog=True);axes[0,0].axhline(0,color='#333333',lw=.7)
    dotbox(axes[0,1],B,'morphology','positive_scale_count',morphs,mnames,'超过半峰值及幅值下限的尺度数')
    response=[];best=[]
    for m in morphs:
        sub=B[B.morphology==m];a=np.array([json.loads(v) for v in sub.scale_responses],dtype=float)
        norm=a/np.maximum(np.nanmax(np.abs(a),axis=1,keepdims=True),1e-8);response.append(np.nanmedian(norm,axis=0))
        best.append(np.bincount(sub.best_scale_index.to_numpy(int),minlength=len(PATTERN_SCALES))/len(sub))
    for ax,data,title in [(axes[1,0],response,'按实例峰值归一化后的响应中位数'),(axes[1,1],best,'优势尺度频率')]:
        im=ax.imshow(data,cmap='YlGnBu',aspect='auto',vmin=0,vmax=1);ax.set_yticks(range(4),[mnames[m] for m in morphs]);ax.set_xticks(range(8),[f'{sy*4}×{sx*4}' for sy,sx in PATTERN_SCALES],rotation=35,ha='right');ax.set_xlabel('扫描向σ × 胎宽向σ / 像素');ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.85)
    save(fig,'图05_形态配对差异与尺度响应','4.2：局部对比与尺度覆盖的总体证据；尺度频率有重叠时不能宣称能靠尺度准确区分四类形态。')
    types=['interior_bubble','edge_bubble','normal_interior','normal_edge_hard'];typenames={'interior_bubble':'内部气泡','edge_bubble':'边缘气泡','normal_interior':'正常内部','normal_edge_hard':'正常边缘高响应'}
    edge=R[R.region_type.isin(types)]
    table('表08_边缘混淆与支持度',aggregate(edge,['split','region_type'],['multiscale_response_raw','local_noise_raw','side_valid_fraction','edge_distance_p10_px','response_over_noise']),'边缘高响应是每正常图选最大值的困难对照；不代表自然误报发生率。')
    fig,axes=plt.subplots(1,3,figsize=(9.4,3.2))
    for typ,color in zip(types,colors):
        sub=edge[edge.region_type==typ];axes[0].scatter(sub.local_noise_raw,sub.multiscale_response_raw,s=12,alpha=.65,c=color,label=typenames[typ],edgecolors='none')
        axes[1].scatter(sub.side_valid_fraction,sub.response_over_noise,s=12,alpha=.65,c=color,edgecolors='none')
    axes[0].set(xlabel='局部高频波动 / 原始单位',ylabel='多尺度响应 / 原始单位');axes[0].set_xscale('symlog',linthresh=.25);axes[0].set_yscale('symlog',linthresh=.25);axes[0].legend(frameon=False,fontsize=6)
    axes[1].set(xlabel='同行背景有效支持比例',ylabel='响应 / 局部波动');axes[1].set_yscale('symlog',linthresh=1)
    dotbox(axes[2],edge,'region_type','edge_distance_p10_px',types,typenames,'距缺测边界10分位 / 像素');axes[2].tick_params(axis='x',labelrotation=20)
    save(fig,'图06_气泡与正常边缘高响应的混淆','4.2：对比幅值、噪声、支持度与边界距离；散点重叠直接保留。需要联合检验，不能仅靠视觉分离宣称分类有效。')
    discrimination=_pf_region_discrimination(edge)
    table('表09_响应及可靠度联合判别',pd.DataFrame(discrimination),'区域级诊断：训练拟合，验证集按90%气泡保留选阈值，再分别报告验证和测试；不是全图检测准确率。')
    fig,axes=plt.subplots(1,3,figsize=(9.4,3.4))
    for level,color in zip(levels,colors):
        sub=D[D.interference==level]
        for _,r in sub.iterrows():axes[0].plot([0,1],[r.common_rms_before,r.common_rms_after],color=color,lw=.55,alpha=.22)
        axes[0].scatter(np.zeros(len(sub)),sub.common_rms_before,s=8,alpha=.5,color=color,label=lnames[level]);axes[0].scatter(np.ones(len(sub)),sub.common_rms_after,s=8,alpha=.5,color=color)
    axes[0].set_xticks([0,1],['补偿前','补偿后']);axes[0].set_ylabel('同图共同RMS / 原始单位（对数轴）');axes[0].set_yscale('log');axes[0].legend(frameon=False,fontsize=6,ncol=2);axes[0].grid(axis='y')
    dotbox(axes[1],D,'interference','common_rms_reduction',levels,lnames,'共同RMS下降比例')
    checks=[]
    for morph in morphs:
        values=numeric(B[B.morphology==morph],'contrast_absolute_change');checks.append([mnames[morph],str(len(values)),f'{np.median(values):.1e}',f'{np.max(values):.1e}'])
    axes[2].axis('off');axes[2].set_title('同行高差绝对变化 / 原始单位')
    tab=axes[2].table(cellText=checks,colLabels=['形态','n','中位数','最大值'],cellLoc='center',bbox=[0,.28,1,.58]);tab.auto_set_font_size(False);tab.set_fontsize(7)
    axes[2].text(.5,.12,'同一行减相同值，局部高差保持\n此性质不等于完整几何无失真',ha='center',va='center',transform=axes[2].transAxes,fontsize=8,color='#39576B')
    save(fig,'图07_径向共同变化抑制与同行差异保持','4.3：补偿后共同RMS属于同源观测诊断；同行高差近似不变是数学性质，不能独立证明三维几何保持。')
    table('表10_真实图补偿分层',aggregate(D,['split','interference'],['common_rms_before','common_rms_after','common_rms_reduction']),'真实图缺少运动真值，因此报告共同起伏代理的降低，不称为机械径向位移精度。')
    table('表11_真实气泡横纵向幅值',aggregate(B,['split','morphology','image_interference'],['contrast_before','contrast_after','contrast_absolute_change','vertical_amplitude_before','vertical_amplitude_after']),'横向同行差异与纵向表观幅值分开；纵向变化既可能去干扰也可能损伤，必须结合注入。')
    inj=J[J.morphology!='none'];table('表12_已知真值注入',aggregate(inj,['morphology','width_fraction_fwhm','motion'],['actual_width_fraction_fwhm','motion_rmse_raw','peak_retention','shape_nrmse']),f'注入变体从属于{J.sample_id.nunique()}张母图，区间不能解释为大量独立轮胎；目标宽度经形状校准，离散网格实际半高全宽单列；仅检验共同项补偿，不含静态基形去除及增强。')
    fig,axes=plt.subplots(2,3,figsize=(9.4,5.5))
    for j,(metric,ylabel) in enumerate([('peak_retention','已知凸起峰值保留比例'),('shape_nrmse','已知形状误差 / 注入峰值'),('motion_rmse_raw','运动估计RMSE / 原始单位')]):
        for m,color in zip(morphs,colors):
            sub=inj[inj.morphology==m].groupby('width_fraction_fwhm')[metric];med=sub.median();q1=sub.quantile(.25);q3=sub.quantile(.75)
            axes[0,j].plot(med.index,med.values,'o-',ms=3,lw=1,color=color,label=mnames[m]);axes[0,j].fill_between(med.index,q1,q3,color=color,alpha=.12)
        axes[0,j].set(xlabel='目标横向FWHM / 有效胎宽',ylabel=ylabel);axes[0,j].grid()
    axes[0,0].axhline(1,color='#888888',ls='--',lw=.8);axes[0,0].legend(frameon=False,fontsize=6,ncol=2)
    for j,r in enumerate(examples[:3]):
        p=payload(r);outside=(p['rows']<p['box'][1])|(p['rows']>=p['box'][3]);before=p['core']-np.nanmedian(p['core'][outside]);after=p['core_after']-np.nanmedian(p['core_after'][outside])
        axes[1,j].plot(p['rows'],before,label='补偿前',color=blue,lw=1);axes[1,j].plot(p['rows'],after,label='减共同项后',color=orange,lw=1)
        axes[1,j].axvspan(p['box'][1],p['box'][3],color=orange,alpha=.12);axes[1,j].set(xlabel='扫描行 / 像素',ylabel='核心相对框外深度 / 原始单位',title=mnames[r['morphology']]+'（各自框外中位归零）');axes[1,j].legend(frameon=False,fontsize=6)
    save(fig,'图08_已知几何保留与宽缓失效边界','4.3：上排有合成真值；下排真实图仅展示表观剖面变化。宽度升高时若峰值保留下降，说明共同项估计会吸收宽缓凸起。')
    table('表13_增强按形态与干扰',aggregate(E[E.role=='bubble'],['split','method','morphology','image_interference'],['contrast_gain','roi_increment_mean','roi_enhanced_fraction']),'增强增益为绝对高差增加，避免小分母相对倍数失真；未获增强的气泡仍计入。')
    table('表14_正常与边缘增强量',aggregate(S[(S.kind=='normal')&np.isclose(S.gain,ENHANCEMENT_GAIN)],['split','method','region','texture'],['increment_mean','increment_p99','enhanced_fraction']),'正常图全部像素纳入，不只统计报警候选；边缘与内部单列。')
    fig,axes=plt.subplots(4,4,figsize=(9.4,7.8))
    for i,r in enumerate(examples):
        p=payload(r);keys=['compensated_patch','ungated_patch','limited_patch','increment_patch'];allvals=np.r_[p[keys[0]].ravel(),p[keys[1]].ravel(),p[keys[2]].ravel()];lo,hi=np.nanpercentile(allvals,[2,98]);vmax=max(abs(lo),abs(hi));vmin=-vmax
        for j,key in enumerate(keys):
            im=axes[i,j].imshow(p[key],cmap='magma' if j==3 else 'RdBu_r',vmin=0 if j==3 else vmin,vmax=ENHANCEMENT_MAX_INCREMENT if j==3 else vmax,extent=p['extent'],aspect='auto')
            b=p['box'];axes[i,j].add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='#222222' if j<3 else '#EEEEEE',lw=.7))
            axes[i,j].set_xlabel('胎宽列 / 像素');axes[i,j].set_ylabel((mnames[r['morphology']]+'\n' if j==0 else '')+'扫描行 / 像素')
            if i==0:axes[i,j].set_title(['仅补偿','取消最终门控增强','受限增强','受限新增量'][j])
            if j==2:fig.colorbar(im,ax=axes[i,:3],fraction=.015,pad=.015,label='原始单位')
        fig.colorbar(im,ax=axes[i,3],fraction=.055,pad=.02)
    save(fig,'图09_相同色阶的受限增强示例','4.4：前三列同一实例使用相同色阶；末列是新增量。黑框为人工框，不能把增强图视为真实几何。')
    fig,axes=plt.subplots(2,2,figsize=(9.4,5.4))
    eb=E[E.role=='bubble'];test=eb[eb.split=='test']
    for ax,frame,group,keys,names,title in [(axes[0,0],eb,'morphology',morphs,mnames,'全部图：按形态'),(axes[0,1],eb,'image_interference',levels,lnames,'全部图：按图像干扰')]:
        for j,method in enumerate(['ungated','limited']):
            for i,k in enumerate(keys):
                vals=numeric(frame[(frame.method==method)&(frame[group]==k)],'contrast_gain')
                if not len(vals):continue
                med=np.median(vals);ax.errorbar(i+(-.12 if j==0 else .12),med,yerr=[[med-np.quantile(vals,.25)],[np.quantile(vals,.75)-med]],fmt='o',color=[orange,blue][j],capsize=3,label=['取消门控','受限'][j] if i==0 else None)
        ax.set_xticks(range(len(keys)),[names[k] for k in keys]);ax.set_ylabel('高差增加：中位数与四分位 / 原始单位');ax.set_title(title);ax.legend(frameon=False,fontsize=6);ax.axhline(0,lw=.5,color='#999999')
    limited=eb[eb.method=='limited'];pivot=limited.pivot_table(index='morphology',columns='image_interference',values='contrast_gain',aggfunc='median').reindex(index=morphs,columns=levels)
    nums=limited.pivot_table(index='morphology',columns='image_interference',values='contrast_gain',aggfunc='count').reindex(index=morphs,columns=levels).fillna(0)
    im=axes[1,0].imshow(pivot,cmap='YlGnBu',aspect='auto');axes[1,0].set_xticks(range(4),[lnames[l] for l in levels]);axes[1,0].set_yticks(range(4),[mnames[m] for m in morphs]);axes[1,0].set_title('受限高差增加中位数；括号为实例数')
    for i in range(4):
        for j in range(4):
            value=pivot.iloc[i,j];count=int(nums.iloc[i,j]);text0=f'{value:.2f}\n(n={count})' if count else '无样本\n(n=0)'
            axes[1,0].text(j,i,text0,ha='center',va='center',fontsize=6,color='white' if np.isfinite(value) and value>1.1 else '#222222')
    fig.colorbar(im,ax=axes[1,0],shrink=.8)
    normal=S[(S.kind=='normal')&(S.region=='edge')&np.isclose(S.gain,ENHANCEMENT_GAIN)]
    dotbox(axes[1,1],normal,'method','increment_mean',['ungated','limited'],{'ungated':'取消门控','limited':'受限'},'正常边缘平均新增量 / 原始单位',symlog=True);axes[1,1].set_title('每点一张正常图的边缘区')
    save(fig,'图10_形态干扰联合分层与边缘放大','4.4：四形态×干扰等级联合检查；正常边缘按母图统计。样本量小的交叉格仅作描述。')
    trade=[]
    for split in ['all','validation','test']:
        sub=S if split=='all' else S[S.split==split]
        for method in ['ungated','limited']:
            for gain in PAPER_GAIN_SWEEP:
                x=sub[(sub.method==method)&np.isclose(sub.gain,gain)]
                n=x[(x.kind=='normal')&(x.region=='edge')];b=x[x.kind=='bubble_roi']
                trade.append({'split':split,'method':method,'gain':gain,'normal_edge_mean_increment':n.increment_mean.mean(),
                    'bubble_contrast_gain_image_balanced':b.groupby('sample_id').contrast_gain.median().mean(),
                    'bubble_any_gain_fraction':float((b.contrast_gain>PAPER_INCREMENT_EPS).mean()),'normal_images':n.sample_id.nunique(),'bubble_images':b.sample_id.nunique(),'instances':len(b)})
    T=pd.DataFrame(trade);table('表15_固定增益扫描权衡',T,'各增益预先指定；每张缺陷图先取实例增益中位数再平均。测试曲线只报告，不选择最佳点。')
    fig,axes=plt.subplots(1,3,figsize=(9.4,3.3))
    for ax,split,title in zip(axes,['all','validation','test'],['全库描述','验证集','既有测试集（非新增盲测）']):
        for method,color in [('ungated',orange),('limited',blue)]:
            sub=T[(T.split==split)&(T.method==method)];ax.plot(sub.normal_edge_mean_increment,sub.bubble_contrast_gain_image_balanced,'o-',ms=4,color=color,label='取消门控' if method=='ungated' else '受限')
            for _,r in sub.iterrows():
                if method=='limited' and not any(np.isclose(r.gain,g) for g in (.2,.8,1.6)):continue
                ax.annotate(f'{r.gain:g}',(r.normal_edge_mean_increment,r.bubble_contrast_gain_image_balanced),fontsize=6,xytext=(4,4 if r.gain==1.6 else 2),textcoords='offset points')
        ax.set(xlabel='正常边缘平均新增量 / 原始单位',ylabel='气泡高差增加（母图均衡） / 原始单位',title=title);ax.legend(frameon=False,fontsize=6);ax.grid()
    save(fig,'图11_气泡增益与正常边缘放大的权衡','4.4：曲线越靠左上越有利；数字为增益系数。同增益比较不等于同噪声预算比较，横坐标不重叠时不能宣称全面优越。')
    _pf_csv(out/'图像示例来源.csv',examplelist)
    gateaudit=_pf_gate_audit(pack)
    table('表16_增强未覆盖原因',pd.DataFrame(gateaudit),'逐实例核对候选中心、评分门槛和实际局部高差增益；原因只作链路诊断，不代替全图检测评价。')
    summary=_pf_conclusions(pack,paired,discrimination,T)
    summary['gate_diagnostics']=dict(Counter(r['reason'] for r in gateaudit))
    spill=[r['local_increment_mass_outside_current_box_fraction'] for r in gateaudit if r['local_increment_mass_outside_current_box_fraction'] is not None]
    summary['local_increment_outside_box_median']=float(np.median(spill)) if spill else None
    summary['statements'].append(f'在有增强的气泡局部窗口内，新增量位于当前人工框外的比例中位数为{np.median(spill):.1%}。它是作用范围诊断，框外可能含其他缺陷或标注边界误差，不能直接称误报率。')
    summary['figures']['图09_相同色阶的受限增强示例']['interpretation']+=' 椭圆示例增强明显越出人工框，说明门控候选范围仍可能过宽；需使用区域支持或软轮廓约束。'
    json_write(out/'结果摘要.json',_pf_clean(summary))
    _pf_csv(out/'逐图结论核查.csv',[{'figure':f['name'],'target':f['meaning'],**summary['figures'].get(f['name'],{})} for f in figures])
    body='<!doctype html><html lang="zh"><meta charset="utf-8"><title>全纹理模式、补偿与增强实验</title><style>body{font:16px/1.65 Microsoft YaHei,Arial;max-width:1180px;margin:30px auto;padding:0 24px;color:#253546;background:#f6f8fb}h1,h2{color:#174f6e}section{background:white;border:1px solid #dce4eb;border-radius:10px;margin:20px 0;padding:20px}img{width:100%;height:auto}table{border-collapse:collapse;font-size:12px;white-space:nowrap}td,th{padding:6px;border:1px solid #dde4ea}.scroll{overflow:auto;max-height:520px}a{color:#176ca1}.note{background:#fff3da;padding:14px;border-left:4px solid #ce8b28}</style><h1>全纹理：模式识别、径向补偿与受限增强</h1>'
    body+=f'<p>仅结果4.1—4.4；实际分析{len(G)}张图、{len(B)}个目标实例。正式图PNG至少900dpi，附PDF；原始数据、标注和旧实验保留。</p>'
    body+='<div class="note">全库包含已研究过的数据，属于扩展复核，不称新增盲测。正常图没有人工干扰等级。法向图不参与算法；深度单位未标定。图级和实例级分组不混用。</div>'
    body+='<section><h2>主要结果与限制</h2>'+''.join('<p>'+html.escape(x)+'</p>' for x in summary['statements'])+'</section>'
    for f in figures:
        claim=summary['figures'].get(f['name'],{})
        body+='<section><h2>'+f['name']+'</h2><p>'+html.escape(f['meaning'])+'</p><p><b>'+html.escape(claim.get('status',''))+'</b> '+html.escape(claim.get('interpretation',''))+'</p><a href="'+f['file']+'"><img loading="lazy" src="'+f['file']+'"></a><p><a href="'+f['pdf']+'">矢量PDF</a> · 点击图像查看900dpi原图</p></section>'
    for t in tables:body+='<section><h2>'+t['name']+'</h2><p>'+html.escape(t['meaning'])+'</p><a href="'+t['file']+'">下载CSV</a><div class="scroll">'+t['html']+'</div></section>'
    body+='<section><h2>指标解释</h2><p>共同RMS下降=1−补偿后共同RMS/补偿前共同RMS。同行高差=核心轨迹减同行邻近背景，框内90分位减框外中位。形状NRMSE=恢复凸起与已知注入凸起的RMSE/注入峰值。峰值保留=恢复中心高度/已知中心高度。高差增加=增强后局部高差−增强前局部高差；正常新增量为正常区域实际加到深度上的数值。</p><p>未标注缺陷图背景不自动作为正常真值；条状、未知与模型边界框不进入目标形态统计，但背景选取仍屏蔽这些框。此处尚不能证明下游检测准确率提高。</p></section></html>'
    (out/'全纹理实验报告.html').write_text(body,encoding='utf-8')
    lines=['# 全纹理结果4.1—4.4核查','']+summary['statements']+['','## 逐图结论']
    for f in figures:
        c=summary['figures'].get(f['name'],{});lines+=['',f'### {f["name"]}：{c.get("status","")}',c.get('interpretation','')]
    lines+=['','## 针对性改进']+summary['recommendations']
    (out/'结果解读与改进建议.md').write_text('\n\n'.join(lines),encoding='utf-8')
    json_write(out/'图表目录.json',{'figures':figures,'tables':[{k:v for k,v in t.items() if k!='html'} for t in tables],'previews_temp':str(preview)})
    print('图表报告完成',out/'全纹理实验报告.html',flush=True)


def _pf_region_discrimination(edge):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import pandas as pd
    data=edge.copy();data['target']=(data.role=='bubble').astype(int);out=[]
    variants=[('仅幅值',['multiscale_response_raw']),('幅值+噪声',['multiscale_response_raw','local_noise_raw']),
        ('幅值+噪声+支持',['multiscale_response_raw','local_noise_raw','side_valid_fraction','roi_valid_fraction','edge_distance_p10_px'])]
    for name,cols in variants:
        x=data[cols].apply(pd.to_numeric,errors='coerce').to_numpy();x=np.sign(x)*np.log1p(np.abs(x));y=data.target.to_numpy()
        tr=data.split.to_numpy()=='train';va=data.split.to_numpy()=='validation';te=data.split.to_numpy()=='test'
        model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=PAPER_SEED))
        counts=data[tr].groupby('sample_id').size();weights=np.array([1/counts[s] for s in data[tr].sample_id]);yt=y[tr]
        for c in [0,1]:weights[yt==c]/=max(weights[yt==c].sum(),1e-9)
        model.fit(x[tr],yt,logisticregression__sample_weight=weights*len(weights));p=model.predict_proba(x)[:,1]
        vp=np.sort(p[va&(y==1)])
        # 离散实例不能用插值10分位，否则43例可能只保留38例(<90%)。
        threshold=float(vp[max(0,len(vp)-int(np.ceil(.90*len(vp))))])
        for part,mask in [('validation',va),('test',te)]:
            pred=p>=threshold
            for role,subset in [('all',mask),('normal_edge_hard',mask&(data.region_type.to_numpy()=='normal_edge_hard')),('edge_bubble',mask&(data.region_type.to_numpy()=='edge_bubble'))]:
                positives=subset&(y==1);negatives=subset&(y==0)
                out.append({'model':name,'split':part,'region':role,'threshold_from_validation':threshold,'n':int(subset.sum()),'images':int(data[subset].sample_id.nunique()),
                    'bubble_retention':float(pred[positives].mean()) if positives.any() else None,'normal_region_pass_rate':float(pred[negatives].mean()) if negatives.any() else None,
                    'auc':float(roc_auc_score(y[subset],p[subset])) if len(np.unique(y[subset]))==2 else None})
    return out


def _pf_conclusions(pack,paired,discrimination,trade):
    import pandas as pd
    G=pd.DataFrame(pack['globals']);R=pd.DataFrame(pack['regions']);E=pd.DataFrame(pack['enhancement']);J=pd.DataFrame(pack['injections']);S=pd.DataFrame(pack['sweep'])
    D=G[G.kind=='defect'];B=R[R.role=='bubble'];P=paired[paired.both_usable]
    med=lambda x:float(pd.to_numeric(x,errors='coerce').median())
    pairwin=float((P.contrast_difference>0).mean());limited=E[(E.role=='bubble')&(E.method=='limited')];plain=E[(E.role=='bubble')&(E.method=='ungated')]
    support=int(B.diagnostic_usable.astype(bool).sum());enhanced=float((limited.contrast_gain>PAPER_INCREMENT_EPS).mean())
    normal=S[(S.kind=='normal')&(S.region=='edge')&np.isclose(S.gain,ENHANCEMENT_GAIN)]
    a=normal[normal.method=='ungated'].increment_mean.mean();b=normal[normal.method=='limited'].increment_mean.mean()
    reduction=1-b/a if a>0 else None
    injection=J[J.morphology!='none'];narrow=med(injection[injection.width_fraction_fwhm==min(PAPER_INJECTION_WIDTHS)].peak_retention);wide=med(injection[injection.width_fraction_fwhm==max(PAPER_INJECTION_WIDTHS)].peak_retention)
    stat=[f'实际纳入{len(G)}张图：缺陷{len(D)}张、正常{len(G)-len(D)}张；四类目标实例{len(B)}个。所有纹理均纳入，原标注未改。',
        f'缺陷图第一主成分能量中位数{med(D.pc1_energy):.3f}，常数方向余弦{med(D.pc1_constant_cosine):.3f}，多间距同向比例{med(D.synchrony_multilag):.3f}。这些是共同变化证据，不是机械运动真值。',
        f'{len(B)}目标实例中实际{support}个具备可靠同行参照；正常配对{len(paired)}组，其中双方可靠{len(P)}组，气泡高差高于正常的比例{pairwin:.1%}。',
        f'共同RMS下降中位数{med(D.common_rms_reduction):.1%}；同行高差绝对变化中位数{med(B.contrast_absolute_change):.3g}。后者不能独立证明完整几何保留。',
        f'注入宽度FWHM从{min(PAPER_INJECTION_WIDTHS):.0%}升到{max(PAPER_INJECTION_WIDTHS):.0%}胎宽时，峰值保留中位数从{narrow:.3f}变为{wide:.3f}，说明宽缓变化的分离边界。',
        f'受限增强气泡高差增加中位数{med(limited.contrast_gain):.3f}，取消最终门控为{med(plain.contrast_gain):.3f}；{enhanced:.1%}的目标实例高差增加超过{PAPER_INCREMENT_EPS}原始单位。',
        f'正常边缘平均新增量：取消最终门控{a:.7f}，受限{b:.7f}，下降{reduction:.4%}（并非严格为零）。抑制背景放大与增强气泡之间存在取舍；尚未验证下游检测收益。']
    disc=pd.DataFrame(discrimination);test=disc[(disc.split=='test')&(disc.region=='all')];descr='；'.join(f'{r.model}：AUC={r.auc:.3f}，气泡保留={r.bubble_retention:.1%}，正常区域通过={r.normal_region_pass_rate:.1%}' for _,r in test.iterrows())
    stat.append('区域诊断既有测试集：'+descr+'。此处使用已知ROI，不是全图检测；正常边缘是固定大小最大响应区域，仍需匹配边界距离、框尺度后复核，防止采样设计使任务变容易。')
    textures=sorted(G[G.kind=='normal'].texture.unique());stat.append('正常实图实际覆盖：'+', '.join(textures)+'；其他纹理缺少正常对照，不跨纹理补齐。')
    motionpair=injection.pivot_table(index=['sample_id','morphology','width_fraction_fwhm'],columns='motion',values='peak_retention')
    if 'small_slow' in motionpair and 'large_fast' in motionpair:
        maxdelta=float((motionpair.small_slow-motionpair.large_fast).abs().max())
        stat.append(f'两种注入运动条件的峰值保留差异最大为{maxdelta:.4g}。纯整行平移模型下算法近似平移等变，形状失真主要受凸起横向覆盖影响；这不代表真实设备所有运动误差已被模拟。')
    fig={}
    def add(name,status,text):fig[name]={'status':status,'interpretation':text}
    add('图01_全库构成','支持数据范围说明','已经覆盖全纹理；小样本形态、纹理及交叉组需要谨慎解释，不能声称类别均衡。')
    add('图02_干扰等级与共同模式','支持共同模式；等级单调性需另检验','幅值、变化速度与同步性不是同一个概念。人工等级混合可见性和纹理影响，不要求小中大所有指标依次升高。')
    add('图03_跨胎宽轨迹与多间距同步','支持模式规律，不支持共享固定波形','不同带同向变化可复现；各图起伏幅度、相位独立，长间距仍可能混入局部结构差异。')
    add('图04_四类气泡与同行背景剖面','部分支持','形态中位例展示同行差异，'+f'但只有{support}/{len(B)}实例达到当前可靠参照条件；边缘、宽框、邻近缺陷会限制可解释性。')
    add('图05_形态配对差异与尺度响应','支持多尺度证据；不证明形态可完全分离',f'双方可靠配对{len(P)}组，气泡大于正常{pairwin:.1%}。尺度响应存在跨形态重叠，应作为适配尺度的理由，而非四类分类器。')
    add('图06_气泡与正常边缘高响应的混淆','单一幅值不足；联合方案按测试结果判断',descr+'。若加入支持度仍有混淆，不能仅提高边缘惩罚，否则真实边缘气泡也会受损。')
    add('图07_径向共同变化抑制与同行差异保持','支持代理抑制与同行差异保持',f'共同RMS下降中位数{med(D.common_rms_reduction):.1%}。RMS与补偿估计同源，不能当独立运动精度；同行差异不变也不是整个缺陷无失真。')
    add('图08_已知几何保留与宽缓失效边界','不支持所有宽度均无失真',f'窄至宽的峰值保留由{narrow:.3f}降至{wide:.3f}。大范围凸起占据参照列，差分中位数会把它吸收到共同项。需要可靠背景列选择和可辨识性回退。')
    add('图09_相同色阶的受限增强示例','支持限定作用范围；不代表所有气泡都增强','示例按中位数规则选定，未根据增强效果挑选。前三列同色阶，末列直接检查增强是否落在人工框附近；完整率见图10和逐例表。')
    add('图10_形态干扰联合分层与边缘放大','支持压制正常放大；气泡覆盖不完全',f'受限增强有{enhanced:.1%}实例高差增益超过设定统计阈值；正常边缘平均增量降低{reduction:.4%}。硬候选门槛会牺牲轻突起和低支持气泡。')
    add('图11_气泡增益与正常边缘放大的权衡','支持权衡分析；未证明全面优越','逐点报告固定增益；只有同一正常放大预算下的重叠区域才可公平比较。此实验不替代后续相同检测器和训练预算下的检测验证。')
    rec=['1. 宽缓气泡：以与候选检测独立的局部差异和跨带一致性生成软背景权重；同时给出多组参照列运动估计的分歧，分歧过大时降低补偿强度。新增权重必须用注入恢复而非仅用共同RMS验证。',
        '2. 轻突起未增强：检查逐实例“候选未生成/模型置信度不足/边缘支持不足/尺度响应低”四类原因，再考虑低幅值高尺度一致性的软门控；原始和补偿图始终保留，避免把未增强解释为无缺陷。',
        '3. 边缘真实气泡与噪声重叠：由距离惩罚改为单侧可用参照、局部噪声校准及跨尺度一致性联合评估，边缘可靠度应表示不确定性而不是直接否定缺陷。',
        '4. 等级混杂：保留人工小中大，同时报告共同幅值、频率/速度等连续量；按纹理分层、母图重采样，避免将纹理差异当作干扰等级效应。',
        '5. 可靠参照不足：扩大同纹理正常库覆盖，增加气泡边界精修；正常配对按同集合与精确纹理，不能为凑样本跨集合或把未标注区域当正常真值。',
        '6. 后续4.5再检验下游检测收益；本轮不根据测试结果调整阈值，不将全库探索称为新盲测。']
    return {'statements':stat,'figures':fig,'recommendations':rec,'key_metrics':{'paired_usable':len(P),'pair_win_fraction':pairwin,'common_reduction_median':med(D.common_rms_reduction),'narrow_peak_retention':narrow,'wide_peak_retention':wide,'enhanced_fraction':enhanced,'normal_edge_increment_reduction':reduction}}



def _pf_gate_audit(pack):
    """对每个目标实例解释门控链路；不修改候选、阈值或真实标注。"""
    import pandas as pd
    out=Path(pack['out']);bundle=joblib.load(out/'全纹理增强门控模型.joblib');answer=[]
    E=pd.DataFrame(pack['enhancement']);E=E[(E.role=='bubble')&(E.method=='limited')]
    measurement={r['instance_id']:r for r in E.to_dict('records')};threshold=max(bundle['threshold'],ENHANCEMENT_MIN_CONFIDENCE)
    for r in pack['records']:
        if not r['instances']:continue
        depth=Path(r['depth_path']);info=depth.stat()
        signature=hashlib.sha256((str(depth.resolve())+str(info.st_mtime_ns)+str(info.st_size)+CORE_FINGERPRINT+str(STRIDE)+str(SCALES)+str(USE_AFFINE_COMMON)+str(INVALID_VALUES)+str(POSITIVE_DEPTH_IS_BULGE)).encode()).hexdigest()
        cache=Path(tempfile.gettempdir())/'tire_multiscale_final_cache'/signature
        if (cache/'features.json').is_file():saved=json.loads((cache/'features.json').read_text(encoding='utf-8'));row={**r,**saved}
        else:row,_=compute_record(r)
        confidence=score_rows([row],bundle['model'])[0]
        for inst in r['instances']:
            box=json.loads(inst['bbox_xyxy']);candidates=[]
            for p,score in zip(row['predictions'],confidence):
                a=p['bbox'];cx=(a[0]+a[2])/2;cy=(a[1]+a[3])/2
                if box[0]<=cx<box[2] and box[1]<=cy<box[3]:candidates.append(float(score))
            item=measurement[inst['instance_id']];gain=item['contrast_gain'];peak=max(candidates,default=None)
            payload_path=Path(pack['scratch'])/r['sample_id']/(inst['instance_id']+'_bubble.npz')
            with np.load(payload_path) as payload:
                inc=payload['increment_patch'];xa,xb,yb,ya=(payload['extent']/STRIDE).astype(int)
                x0,y0,x1,y1=_pd_box(box,(row['shape'][0]//STRIDE+1,row['shape'][1]//STRIDE+1))
                inside=np.zeros(inc.shape,bool);inside[max(0,y0-ya):min(inc.shape[0],y1-ya),max(0,x0-xa):min(inc.shape[1],x1-xa)]=True
                total=float(np.nansum(inc));spill=float(np.nansum(inc[~inside])/total) if total>0 else None
            if not candidates:reason='人工框内无候选中心'
            elif peak<threshold:reason='有候选但评分低于增强门槛'
            elif gain is None:reason='局部高差无有效参照，不能评价增益'
            elif gain<=PAPER_INCREMENT_EPS:reason='候选已通过但局部高差增益小，需查作用范围与背景同时增强'
            else:reason='局部高差已增强'
            answer.append({'sample_id':r['sample_id'],'instance_id':inst['instance_id'],'depth_path':r['depth_path'],'bbox_xyxy':inst['bbox_xyxy'],
                'split':r['split'],'texture':r['texture'],'interference':r['interference'],'morphology':json.loads(inst['morphologies'])[0],
                'candidate_centers_in_box':len(candidates),'max_candidate_score':peak,'effective_gate_threshold':threshold,
                'contrast_gain':gain,'roi_increment_mean':item['roi_increment_mean'],
                'local_increment_mass_outside_current_box_fraction':spill,'reason':reason})
    _pf_csv(out/'逐实例增强未覆盖原因.csv',answer)
    df=pd.DataFrame(answer);df.groupby(['split','morphology','interference','reason']).size().rename('instances').reset_index().to_csv(out/'表'/'表16_增强链路原因分组.csv',index=False,encoding='utf-8-sig')
    return answer



def _en_pick_motion_examples(G,scratch):
    import pandas as pd
    if PAPER_TRACE_EXAMPLES is not None:
        if set(PAPER_TRACE_EXAMPLES)!={'low','medium','high'}:raise ValueError('PAPER_TRACE_EXAMPLES必须包含low、medium、high三个文件名')
        result=[]
        for level in ('low','medium','high'):
            name=PAPER_TRACE_EXAMPLES[level];matches=G[G['name']==name]
            if len(matches)!=1:raise ValueError(f'图3指定文件在测量结果中必须唯一匹配：{name}，实际{len(matches)}条')
            r=matches.iloc[0]
            with np.load(scratch/r.sample_id/'bands.npz') as f:tr=f['before'][:,::3]
            common=np.nanmedian(tr,axis=1)
            error=float(np.sqrt(np.nanmean((tr-common[:,None])**2))/max(np.sqrt(np.nanmean(common**2)),1e-6))
            result.append({'level':level,'label':level.title()+' interference','sample_id':r.sample_id,'name':name,
                'interference':level,'recorded_interference':r.interference,'kind':r.kind,
                'common_range':float(r.common_range_p95p05),'band_disagreement':error,
                'selection':'user-specified image and illustrative level; original dataset label unchanged'})
        if len({r['sample_id'] for r in result})!=3:raise ValueError('图3三个等级必须指定不同图像')
        return result
    G=G[(G.kind=='defect')&G.interference.isin(['low','medium','high'])]
    rows=[]
    for _,r in G.iterrows():
        with np.load(scratch/r.sample_id/'bands.npz') as f:tr=f['before'][:,::3]
        common=np.nanmedian(tr,axis=1)
        error=float(np.sqrt(np.nanmean((tr-common[:,None])**2))/max(np.sqrt(np.nanmean(common**2)),1e-6))
        rows.append({**r.to_dict(),'overlap_error':error})
    frame=pd.DataFrame(rows);result=[]
    low=frame[(frame.interference=='low')&(frame.overlap_error<=PAPER_TRACE_MAX_MISMATCH)]
    high=frame[(frame.interference=='high')&(frame.overlap_error<=PAPER_TRACE_MAX_MISMATCH)]
    if low.empty or high.empty:raise ValueError('No trajectory examples meet overlap threshold; adjust PAPER_TRACE_MAX_MISMATCH explicitly.')
    low=low.loc[low.common_range_p95p05.idxmin()];high=high.loc[high.common_range_p95p05.idxmax()]
    middle=frame[(frame.interference=='medium')&(frame.overlap_error<=PAPER_TRACE_MAX_MISMATCH)&(frame.common_range_p95p05>low.common_range_p95p05)&(frame.common_range_p95p05<high.common_range_p95p05)]
    if middle.empty:raise ValueError('No ordered medium example; adjust overlap threshold explicitly.')
    target=(low.common_range_p95p05+high.common_range_p95p05)/2;middle=middle.loc[(middle.common_range_p95p05-target).abs().idxmin()]
    for level,r in zip(['low','medium','high'],[low,middle,high]):
        result.append({'level':level,'label':level.title()+' interference','sample_id':r.sample_id,'name':r['name'],'interference':level,'recorded_interference':level,'kind':r.kind,'common_range':float(r.common_range_p95p05),'band_disagreement':float(r.overlap_error),'selection':'automatic amplitude ordering with high band overlap'})
    return result


def _en_record_maps(record,expand_px=100,for_enhancement=False,model_bundle=None):
    z,shape=read(record['depth_path']);x,maps,noise,distance=_pd_maps(z);feat=features(z)
    blocked=np.zeros(z.shape,bool)
    for inst in record['all_instances']:
        x0,y0,x1,y1=_pd_box(json.loads(inst['bbox_xyxy']),z.shape);blocked[y0:y1,x0:x1]=True
    return z,x,maps,noise,distance,feat,blocked,shape


def _en_crop(record,region,expand_px=100):
    z,x,maps,noise,distance,feat,blocked,shape=_en_record_maps(record,expand_px)
    orig=json.loads(region['bbox_xyxy']);_,original=_pd_roi(x,maps,noise,distance,orig,blocked)
    if original is None:return None
    old=original['extent'];xa=max(0,int(old[0])-expand_px);xb=min(shape[1],int(old[1])+expand_px);ya=max(0,int(old[3])-expand_px);yb=min(shape[0],int(old[2])+expand_px)
    x0,y0,x1,y1=_pd_box([xa,ya,xb,yb],x.shape)
    _,after=_pd_roi(x-feat['common'][:,None],maps,noise,distance,orig,blocked)
    original.update({'patch':x[y0:y1,x0:x1],'extent':np.array([x0*STRIDE,x1*STRIDE,y1*STRIDE,y0*STRIDE]),
        'profile_rows':original['rows'],'profile_core':original['core'],'profile_background':original['background'],
        'profile_difference':original['difference'],'profile_core_after':after['core'],'record':record['sample_id']})
    return original



def _en_enh_crop(record,region,model_bundle,expand_px=100):
    z,x,maps,noise,distance,feat,blocked,shape=_en_record_maps(record,expand_px)
    row,_=compute_record(record);scores=score_rows([row],model_bundle['model'])[0];gate,increment=enhancement_maps(feat,row['predictions'],scores,model_bundle['threshold'])
    orig=json.loads(region['bbox_xyxy']);_,context=_pd_roi(x,maps,noise,distance,orig,blocked);bounds=context['extent'];ex=[max(0,int(bounds[0])-expand_px),max(0,int(bounds[3])-expand_px),min(shape[1],int(bounds[1])+expand_px),min(shape[0],int(bounds[2])+expand_px)]
    x0,y0,x1,y1=_pd_box(ex,feat['residual'].shape);p={'box':np.asarray(orig),'extent':np.array([x0*STRIDE,x1*STRIDE,y1*STRIDE,y0*STRIDE]),'compensated_patch':feat['residual'][y0:y1,x0:x1],
        'ungated_patch':feat['residual'][y0:y1,x0:x1]+np.minimum(ENHANCEMENT_GAIN*np.maximum(feat['amplitude'][y0:y1,x0:x1],0),ENHANCEMENT_MAX_INCREMENT),
        'limited_patch':feat['residual'][y0:y1,x0:x1]+increment[y0:y1,x0:x1],'increment_patch':increment[y0:y1,x0:x1]}
    return p


def _en_display_scale(p,keys,symmetric=False):
    """统一的显示规则：稳健上下文范围并覆盖框内主体；绝不改写深度或实验指标。"""
    from matplotlib.ticker import MaxNLocator
    q=PAPER_DISPLAY_QUANTILES;rq=PAPER_DISPLAY_ROI_QUANTILES
    if not (0<=q[0]<q[1]<=100 and 0<=rq[0]<rq[1]<=100):raise ValueError('显示分位数必须满足0≤下限<上限≤100')
    shape=p[keys[0]].shape;h,w=shape;left,right,bottom,top=p['extent'];box=p['box']
    xs=left+(np.arange(w)+.5)*(right-left)/w;ys=top+(np.arange(h)+.5)*(bottom-top)/h
    inside=((ys>=box[1])&(ys<box[3]))[:,None]&((xs>=box[0])&(xs<box[2]))[None,:]
    limits=[];finite_values={};roi_values={}
    for key in keys:
        a=np.asarray(p[key]);finite_values[key]=a[np.isfinite(a)];roi_values[key]=a[inside&np.isfinite(a)]
        if not len(finite_values[key]) or not len(roi_values[key]):raise ValueError('展示窗口或缺陷框内缺少有效深度')
        limits.extend(np.percentile(finite_values[key],q));limits.extend(np.percentile(roi_values[key],rq))
    lo,hi=min(limits),max(limits)
    if symmetric:
        # Round the half-range directly so tick placement cannot unnecessarily double the display range.
        half=max(abs(lo),abs(hi),1e-6);unit=10.**np.floor(np.log10(half))
        nice=np.array([1,1.2,1.5,2,2.5,3,4,5,6,8,10])*unit
        half=float(nice[nice>=half][0]);ticks=np.linspace(-half,half,5)
    else:
        if hi-lo<1e-6:lo-=.5;hi+=.5
        ticks=MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]).tick_values(lo,hi)
    lo,hi=float(ticks[0]),float(ticks[-1]);saturation={}
    for key in keys:
        a=finite_values[key];r=roi_values[key]
        saturation[key]={'below_fraction':float(np.mean(a<lo)),'above_fraction':float(np.mean(a>hi)),
            'roi_outside_fraction':float(np.mean((r<lo)|(r>hi))),'finite_minimum':float(a.min()),'finite_maximum':float(a.max())}
    return {'minimum':lo,'maximum':hi,'ticks':ticks.tolist(),'zero_centered':symmetric,
        'context_percentiles':list(q),'roi_percentiles':list(rq),'saturation':saturation}


def _en_pick_enhancement_examples(E,pack):
    """按用户确认的原图与实例选择图9；自动选例是显式可选的历史策略。"""
    import pandas as pd
    morphs=list(PAPER_MORPHOLOGIES);selected=[]
    if PAPER_FIG09_EXAMPLES is not None:
        if set(PAPER_FIG09_EXAMPLES)!=set(morphs):raise ValueError('PAPER_FIG09_EXAMPLES必须为每种目标形态指定一个实例')
        for morph in morphs:
            request=PAPER_FIG09_EXAMPLES[morph]
            sub=E[(E.role=='bubble')&(E.method=='limited')&np.isclose(E.gain,ENHANCEMENT_GAIN)&
                (E.morphology==morph)&(E['name']==request['name'])&(E.instance_id==request['instance_id'])]
            if len(sub)!=1:raise ValueError(f'图9选例必须唯一匹配原图、形态与实例：{morph} {request}，实际{len(sub)}条')
            selected.append({**sub.iloc[0].to_dict(),'selection':'user-selected from the full preview gallery; exact instance confirmed',
                'preview_id':request.get('preview_id','')})
        return selected
    auditpath=Path(pack['out'])/'逐实例增强未覆盖原因.csv'
    if not auditpath.exists():
        (Path(pack['out'])/'表').mkdir(exist_ok=True)
        _pf_gate_audit(pack)
    audit=pd.read_csv(auditpath).set_index('instance_id')
    for morph in morphs:
        sub=E[(E.role=='bubble')&(E.method=='limited')&np.isclose(E.gain,ENHANCEMENT_GAIN)&(E.morphology==morph)].dropna(subset=['contrast_gain']).copy()
        if sub.empty:raise ValueError('该形态没有可自动选取的有效增益实例：'+morph)
        sub['_gain_rank']=sub.contrast_gain.round(4)
        sub['_spill']=sub.instance_id.map(audit.local_increment_mass_outside_current_box_fraction).fillna(1.)
        sub=sub.sort_values(['_gain_rank','_spill','instance_id'],ascending=[False,True,True],kind='stable')
        selected.append({**sub.iloc[0].to_dict(),'selection':'maximum contrast gain (rounded to 4 decimals); tie broken by lower outside-box increment fraction','preview_id':''})
    return selected


def _pf_report_english(pack,out_override=None):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.colors import TwoSlopeNorm, Normalize
    from collections import Counter
    out=Path(out_override or PAPER_RENDER_OUTPUT);scratch=Path(pack['scratch']);figdir=out/'Figures';tabdir=out/'Tables';out.mkdir(parents=True,exist_ok=True);figdir.mkdir(exist_ok=True);tabdir.mkdir(exist_ok=True);preview=scratch/'english_previews';preview.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'grid.alpha':.2,'savefig.facecolor':'white','pdf.fonttype':42,'figure.constrained_layout.use':True})
    colors=['#2878A5','#D9862D','#39988A','#A6679B'];blue,orange,green,purple=colors
    morphs=list(PAPER_MORPHOLOGIES);mnames=PAPER_MORPHOLOGY_LABELS;levels=['low','medium','high'];lnames={'low':'Low','medium':'Medium','high':'High'}
    G=pd.DataFrame(pack['globals']);R=pd.DataFrame(pack['regions']);E=pd.DataFrame(pack['enhancement']);S=pd.DataFrame(pack['sweep']);J=pd.DataFrame(pack['injections']);records={r['sample_id']:r for r in pack['records']};D=G[(G.kind=='defect')&G.interference.isin(levels)];B=R[R.role=='bubble'];N=R[R.role=='normal_matched']
    selected={f'fig{v:02d}' if isinstance(v,int) else str(v).lower() for v in (PAPER_ONLY_FIGURES if PAPER_ONLY_FIGURES is not None else range(2,12))}
    if not selected or not selected <= {f'fig{i:02d}' for i in range(1,12)}:raise ValueError('PAPER_ONLY_FIGURES应为None或1—11的非空编号列表')
    if selected & {'fig02','fig03'}:
        # Only recompute band summaries if the requested plots use them.
        for row in pack['globals']:
            with np.load(scratch/row['sample_id']/'bands.npz') as f:tr=f['before']
            disagreements=[]
            for lag in PAPER_COMMON_LAGS:
                q=tr[lag:]-tr[:-lag];common=np.nanmedian(q,axis=1,keepdims=True);v=float(np.sqrt(np.nanmean((q-common)**2))/max(np.sqrt(np.nanmean(common**2)),PATTERN_NOISE_FLOOR));row[f'band_amplitude_disagreement_lag{lag*STRIDE}']=v;disagreements.append(v)
            row['band_amplitude_disagreement']=float(np.median(disagreements))
    D=pd.DataFrame([r for r in pack['globals'] if r['kind']=='defect' and r['interference'] in levels]);G=pd.DataFrame(pack['globals'])
    examples=[]
    for morph in morphs:
        sub=B[(B.morphology==morph)&B.diagnostic_usable.astype(bool)].dropna(subset=['paired_contrast_raw'])
        if sub.empty:sub=B[B.morphology==morph].dropna(subset=['paired_contrast_raw'])
        if morph=='pointed':
            scores=[]
            for _,r in sub.iterrows():
                with np.load(scratch/r.sample_id/(r.pair_id+'_bubble.npz')) as f:bg=f['background']
                scores.append(float(np.nanpercentile(bg,95)-np.nanpercentile(bg,5)))
            sub=sub.assign(_background_range=scores);idx=sub._background_range.idxmin()
        else:idx=(sub.paired_contrast_raw-sub.paired_contrast_raw.median()).abs().idxmin()
        examples.append(sub.loc[idx].to_dict())
    enhancement_examples=_en_pick_enhancement_examples(E,pack) if 'fig09' in selected else []
    motion_examples=_en_pick_motion_examples(G,scratch) if 'fig03' in selected else []
    source=[]
    def csvout(name,frame):
        path=tabdir/(name if name.endswith('.csv') else name+'.csv');frame.to_csv(path,index=False,encoding='utf-8-sig');return path.name
    def save(fig,name):
        # 主面板按绘制顺序逐行编号。色条、图例以及独立的单面板图不编号。
        panels = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
        if len(panels) > 1:
            for index, ax in enumerate(panels):
                title = ax.get_title()
                size = ax.title.get_fontsize()
                ax.set_title('')
                label = chr(ord('a') + index)
                ax.set_title(rf'$\mathbf{{({label})}}$  {title}'.rstrip(),
                             loc='left', fontsize=size)
        fig.savefig(preview/(name+'.png'),dpi=140,bbox_inches='tight',pad_inches=.05);fig.savefig(figdir/(name+'.png'),dpi=max(900,PAPER_DPI),bbox_inches='tight',pad_inches=.05);fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight',pad_inches=.05);plt.close(fig);print('Rendered '+name,flush=True)
    def numeric(frame,col):return pd.to_numeric(frame[col],errors='coerce').dropna().to_numpy(float)
    def dotbox(ax,frame,group,col,keys,names,ylabel,show_n=False,symlog=False):
        rng=np.random.default_rng(PAPER_SEED);data=[numeric(frame[frame[group]==k],col) for k in keys]
        for i,v in enumerate(data):
            if not len(v):continue
            bp=ax.boxplot([v],positions=[i],widths=.48,showfliers=False,patch_artist=True,medianprops={'color':'#172B3A','linewidth':1.2},whiskerprops={'color':'#8794A0'},capprops={'color':'#8794A0'});bp['boxes'][0].set(facecolor=colors[i%len(colors)],alpha=.25,edgecolor=colors[i%len(colors)]);ax.scatter(i+rng.uniform(-.16,.16,len(v)),v,s=6,alpha=.5,color=colors[i%len(colors)],edgecolors='none')
        labels=[names[k]+(f'\n(n={len(v)})' if show_n else '') for k,v in zip(keys,data)];ax.set_xticks(range(len(keys)),labels);ax.set_ylabel(ylabel);ax.grid(axis='y');
        if symlog:ax.set_yscale('symlog',linthresh=.1)
    paired=B.merge(N,on='pair_id',suffixes=('_bubble','_normal'));paired['contrast_difference']=paired.paired_contrast_raw_bubble-paired.paired_contrast_raw_normal;paired['morphology']=paired.morphology_bubble;paired['both_usable']=paired.diagnostic_usable_bubble.astype(bool)&paired.diagnostic_usable_normal.astype(bool);validpaired=paired[paired.both_usable]
    crops=[_en_crop(records[r['sample_id']],r,PAPER_CONTEXT_EXPAND_PX) for r in examples] if selected & {'fig04','fig08'} else []
    source_path=tabdir/'Figure_source_index.csv'
    if source_path.exists():source=pd.read_csv(source_path).fillna('').to_dict('records')
    source=[r for r in source if not any(f'Fig{i:02d}' in r.get('figure','') for i in range(1,12) if f'fig{i:02d}' in selected)]
    # Dataset counts belong in tables, not a standalone Figure 1. Refresh them for every selective run.
    dataset_rows=[{'Unit':'Images','Group':'All images','Count':len(G)},
        {'Unit':'Images','Group':'Defect images','Count':len(D)},
        {'Unit':'Images','Group':'Normal images','Count':int((G.kind=='normal').sum())}]
    dataset_rows.extend({'Unit':'Defect images','Group':lnames[k]+' interference','Count':int((D.interference==k).sum())} for k in levels)
    dataset_rows.append({'Unit':'Target instances','Group':'All four morphologies','Count':len(B)})
    dataset_rows.extend({'Unit':'Target instances','Group':mnames[k],'Count':int((B.morphology==k).sum())} for k in morphs)
    dataset_table=pd.DataFrame(dataset_rows)
    csvout('Table01_dataset_composition.csv',dataset_table)
    csvout('Table02_morphology_counts.csv',pd.DataFrame({'morphology':[mnames[k] for k in morphs],'instances':[int((B.morphology==k).sum()) for k in morphs]}))
    if 'fig02' in selected:
        # Figure 2: no n on x ticks.
        fig,axes=plt.subplots(2,3,figsize=(8.2,4.8));cols=['common_range_p95p05','common_speed_raw_per_px','pc1_energy','pc1_constant_cosine','synchrony_multilag','band_amplitude_disagreement'];yl=['Common-track range\n(95th–5th percentile; raw unit)','Adjacent-row change\n(raw unit/pixel)','PC1 energy fraction','PC1–constant-direction cosine','Multi-lag same-direction fraction','Cross-band amplitude mismatch /\ncommon RMS']
        for ax,c,y in zip(axes.flat,cols,yl):dotbox(ax,D,'interference',c,levels,lnames,y,show_n=False,symlog=c in cols[:2])
        save(fig,'Fig02_common_motion_by_interference');csvout('Table03_common_motion_by_interference.csv',D.groupby('interference')[cols].median().reset_index())
    if 'fig03' in selected:
        # Figure 3: selected-image trajectories on the left; level-group median/IQR on the right (no connecting line).
        fig,axes=plt.subplots(3,2,figsize=(8.8,5.8),gridspec_kw={'width_ratios':[2,1]});handles=[];trace_colors=list(plt.get_cmap('tab10').colors[:8]);trace_arrays=[];lag_summary=[]
        for ex in motion_examples:
            with np.load(scratch/ex['sample_id']/'bands.npz') as f:trace_arrays.append(f['before'][:,::3])
        common_ylim=(min(float(np.nanmin(t)) for t in trace_arrays),max(float(np.nanmax(t)) for t in trace_arrays))
        for row,ex in enumerate(motion_examples):
            with np.load(scratch/ex['sample_id']/'bands.npz') as f:tr=f['before']
            t=np.arange(len(tr))*STRIDE
            for j in range(8):axes[row,0].plot(t,tr[:,j*3],lw=.55,alpha=.75,color=trace_colors[j],label=f'Band {j*3+1}')
            axes[row,0].set_title(ex['label']);axes[row,0].set_ylim(common_ylim);axes[row,0].set_xlabel('Scan position (pixel)');axes[row,0].set_ylabel('Centered depth\n(raw unit)');axes[row,0].grid()
            level_group=D[D.interference==ex['interference']]
            for lag in PAPER_COMMON_LAGS:
                values=numeric(level_group,f'band_amplitude_disagreement_lag{lag*STRIDE}')
                if not len(values):raise ValueError('图3右侧等级组无有效测量：'+ex['interference'])
                q25,median,q75=np.quantile(values,[.25,.5,.75])
                axes[row,1].errorbar(lag*STRIDE,median,yerr=[[median-q25],[q75-median]],fmt='o',linestyle='none',color=colors[row],capsize=3)
                lag_summary.append({'interference':ex['interference'],'lag_pixels':lag*STRIDE,'valid_images':len(values),
                    'median':float(median),'q25':float(q25),'q75':float(q75),'population':'all annotated defect images in this interference level'})
            axes[row,1].set_xscale('log');axes[row,1].set_xlabel('Difference lag (pixels)');axes[row,1].set_ylabel('Amplitude mismatch /\ncommon RMS');axes[row,1].grid()
            source.append({'figure':'Fig03','selection':ex['selection'],'display_level':ex['interference'],
                'recorded_interference':ex['recorded_interference'],'kind':ex['kind'],
                'sample_id':ex['sample_id'],'name':ex['name'],'common_range':ex['common_range'],'band_disagreement':ex['band_disagreement'],
                'right_panel':'interference-group median and interquartile range','right_group_images':len(level_group)})
        handles=[plt.Line2D([0],[0],color=trace_colors[j],lw=1,label=f'Band {j*3+1}') for j in range(8)];fig.legend(handles=handles,loc='outside upper center',ncol=8,frameon=False,fontsize=7);save(fig,'Fig03_representative_band_traces')
        csvout('Table04_representative_examples.csv',pd.DataFrame([r for r in source if r.get('figure')=='Fig03']))
        csvout('Table04b_Fig03_group_median_IQR.csv',pd.DataFrame(lag_summary))
    if 'fig04' in selected:
        # Figure 4: per-example ranges preserve local detail even when the whole crop has a depth offset.
        color_scales=[];fig,axes=plt.subplots(4,3,figsize=(9.6,8.0),gridspec_kw={'width_ratios':[1.08,1.2,1.2]})
        for i,(r,p) in enumerate(zip(examples,crops)):
            scale=_en_display_scale(p,['patch']);color_scales.append({'morphology':mnames[r['morphology']],'name':r['name'],**scale})
            im=axes[i,0].imshow(p['patch'],cmap='RdBu_r',norm=Normalize(scale['minimum'],scale['maximum']),extent=p['extent'],aspect='auto');box=p['box'];axes[i,0].add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,color='#222',lw=.8));axes[i,0].set_title(mnames[r['morphology']]+' — centered depth',fontsize=8);axes[i,0].set_xlabel('Width direction (pixel)');axes[i,0].set_ylabel('Scan direction (pixel)');
            fig.colorbar(im,ax=axes[i,0],fraction=.045,pad=.025,ticks=scale['ticks'],extend='both',label='Depth (raw unit)')
            axes[i,1].plot(p['profile_rows'],p['profile_core'],color=orange,label='Core');axes[i,1].plot(p['profile_rows'],p['profile_background'],color=blue,label='Adjacent background');axes[i,1].axvspan(box[1],box[3],color=orange,alpha=.12);axes[i,1].set_ylabel('Centered depth (raw unit)');axes[i,1].set_xlabel('Scan direction (pixel)');axes[i,1].grid();axes[i,1].legend(frameon=False,fontsize=6,ncol=2)
            axes[i,2].plot(p['profile_rows'],p['profile_difference'],color=green);axes[i,2].axhline(0,color='#777',lw=.6);axes[i,2].axvspan(box[1],box[3],color=orange,alpha=.12);axes[i,2].set_title(f'Local excess contrast = {r["paired_contrast_raw"]:.2f}');axes[i,2].set_ylabel('Core − background (raw unit)');axes[i,2].set_xlabel('Scan direction (pixel)');axes[i,2].grid()
        save(fig,'Fig04_morphology_background_profiles');json_write(out/'Fig04_color_limits.json',{'rule':'Independent robust crop ranges with equally spaced ticks; white is the displayed midpoint, not a fixed zero. Display saturation only; profiles and measurements unchanged.','context_expansion_pixels':PAPER_CONTEXT_EXPAND_PX,'examples':color_scales});csvout('Table05_Fig04_example_sources.csv',pd.DataFrame([{'morphology':mnames[r['morphology']],'sample_id':r['sample_id'],'name':r['name'],'bbox_xyxy':r['bbox_xyxy'],'selection':'median local contrast among reliable examples; sharp-peaked: minimum adjacent-background range'} for r in examples]))
    if 'fig05' in selected:
        # Figure 5.
        paired=B.merge(N,on='pair_id',suffixes=('_bubble','_normal'));paired['contrast_difference']=paired.paired_contrast_raw_bubble-paired.paired_contrast_raw_normal;paired['morphology']=paired.morphology_bubble;paired['both_usable']=paired.diagnostic_usable_bubble.astype(bool)&paired.diagnostic_usable_normal.astype(bool);validpaired=paired[paired.both_usable]
        fig,axes=plt.subplots(2,2,figsize=(8.3,5.0));dotbox(axes[0,0],validpaired,'morphology','contrast_difference',morphs,mnames,'Bubble − matched normal contrast\n(raw unit)',False,True);axes[0,0].axhline(0,color='#333',lw=.7);dotbox(axes[0,1],B,'morphology','positive_scale_count',morphs,mnames,'Number of positive scales');response=[];best=[]
        for m0 in morphs:
            sub=B[B.morphology==m0];a=np.array([json.loads(v) for v in sub.scale_responses],dtype=float);response.append(np.nanmedian(a/np.maximum(np.nanmax(np.abs(a),axis=1,keepdims=True),1e-8),axis=0));best.append(np.bincount(sub.best_scale_index.to_numpy(int),minlength=len(PATTERN_SCALES))/len(sub))
        for ax,data,title in [(axes[1,0],response,'Normalized multi-scale response'),(axes[1,1],best,'Dominant-scale frequency')]:
            im5=ax.imshow(data,cmap='YlGnBu',aspect='auto',vmin=0,vmax=1);ax.set_yticks(range(4),[mnames[m0] for m0 in morphs]);ax.set_xticks(range(8),[f'{sy*4}×{sx*4}' for sy,sx in PATTERN_SCALES],rotation=35,ha='right');ax.set_xlabel('Scan σ × width σ (pixels)');ax.set_title(title);fig.colorbar(im5,ax=ax,shrink=.85)
        save(fig,'Fig05_morphology_contrast_and_scale');csvout('Table06_morphology_pairwise_summary',validpaired.groupby('morphology').contrast_difference.agg(['count','median','mean']).reset_index())
    if 'fig06' in selected:
        # Figure 6 and diagnostics.
        types=['interior_bubble','edge_bubble','normal_interior','normal_edge_hard'];tn={'interior_bubble':'Interior bubble','edge_bubble':'Edge bubble','normal_interior':'Normal interior','normal_edge_hard':'Normal edge\nhigh response'};edge=R[R.region_type.isin(types)]
        fig,axes=plt.subplots(1,3,figsize=(9.2,3.2))
        for typ,color in zip(types,colors):
            sub=edge[edge.region_type==typ];axes[0].scatter(sub.local_noise_raw,sub.multiscale_response_raw,s=12,alpha=.65,c=color,label=tn[typ],edgecolors='none');axes[1].scatter(sub.side_valid_fraction,sub.response_over_noise,s=12,alpha=.65,c=color,edgecolors='none')
        axes[0].set(xlabel='Local high-frequency fluctuation\n(raw unit)',ylabel='Multi-scale response (raw unit)');axes[0].set_xscale('symlog',linthresh=.25);axes[0].set_yscale('symlog',linthresh=.25);axes[0].legend(frameon=False,fontsize=6);axes[1].set(xlabel='Adjacent-background support',ylabel='Response / local fluctuation');axes[1].set_yscale('symlog',linthresh=1);dotbox(axes[2],edge,'region_type','edge_distance_p10_px',types,tn,'Distance to invalid boundary\n(10th percentile; pixel)',False);axes[2].tick_params(axis='x',labelrotation=22);save(fig,'Fig06_edge_response_confusion')
    if 'fig07' in selected:
        # Figure 7.
        fig,axes=plt.subplots(1,3,figsize=(8.8,2.9));
        for level,color in zip(levels,colors):
            sub=D[D.interference==level]
            for _,rr in sub.iterrows():axes[0].plot([0,1],[rr.common_rms_before,rr.common_rms_after],color=color,lw=.55,alpha=.22)
            axes[0].scatter(np.zeros(len(sub)),sub.common_rms_before,s=8,color=color,alpha=.5,label=lnames[level]);axes[0].scatter(np.ones(len(sub)),sub.common_rms_after,s=8,color=color,alpha=.5)
        axes[0].set_xticks([0,1],['Before','After']);axes[0].set_ylabel('Image-level common RMS (raw unit)');axes[0].set_yscale('log');axes[0].legend(frameon=False,fontsize=6);dotbox(axes[1],D,'interference','common_rms_reduction',levels,lnames,'Common-RMS reduction ratio',False);checks=[]
        for m0 in morphs:
            v=numeric(B[B.morphology==m0],'contrast_absolute_change');checks.append([mnames[m0],str(len(v)),f'{np.median(v):.1e}',f'{np.max(v):.1e}'])
        axes[2].axis('off');tab=axes[2].table(cellText=checks,colLabels=['Morphology','Count','Median','Maximum'],colWidths=[.34,.17,.24,.25],cellLoc='center',bbox=[0,.15,1,.73]);tab.auto_set_font_size(False);tab.set_fontsize(6.8);axes[2].set_title('Absolute change in row-wise contrast',fontsize=8);save(fig,'Fig07_compensation_and_contrast_preservation')
    if 'fig08' in selected:
        # Figure 8 with all four morphology real profiles.
        inj=J[J.morphology!='none'];fig=plt.figure(figsize=(10.2,5.0));outer=fig.add_gridspec(2,1);topgrid=outer[0].subgridspec(1,3);bottomgrid=outer[1].subgridspec(1,4);axes0=[fig.add_subplot(topgrid[j]) for j in range(3)];axes1=[fig.add_subplot(bottomgrid[j]) for j in range(4)];
        for j,(metric,ylabel) in enumerate([('peak_retention','Peak retention'),('shape_nrmse','Shape NRMSE'),('motion_rmse_raw','Motion-estimation RMSE')]):
            for m0,color in zip(morphs,colors):
                sub=inj[inj.morphology==m0].groupby('width_fraction_fwhm')[metric];med=sub.median();q1=sub.quantile(.25);q3=sub.quantile(.75);axes0[j].plot(med.index,med.values,'o-',ms=3,lw=1,color=color,label=mnames[m0]);axes0[j].fill_between(med.index,q1,q3,color=color,alpha=.12)
            axes0[j].set(xlabel='Target width FWHM / usable width',ylabel=ylabel);axes0[j].grid()
        axes0[0].axhline(1,color='#888',ls='--',lw=.8);axes0[0].legend(frameon=False,fontsize=6,ncol=2);
        for j,(r,p) in enumerate(zip(examples,crops)):
            outside=(p['profile_rows']<p['box'][1])|(p['profile_rows']>=p['box'][3]);before=p['profile_core']-np.nanmedian(p['profile_core'][outside]);after=p['profile_core_after']-np.nanmedian(p['profile_core_after'][outside]);axes1[j].plot(p['profile_rows'],before,color=blue,lw=1,label='Before');axes1[j].plot(p['profile_rows'],after,color=orange,lw=1,label='After');axes1[j].axvspan(p['box'][1],p['box'][3],color=orange,alpha=.12);axes1[j].set_title(mnames[r['morphology']]);axes1[j].set_xlabel('Scan direction (pixel)');axes1[j].set_ylabel('Relative core depth (raw unit)');axes1[j].grid();axes1[j].legend(frameon=False,fontsize=6)
        save(fig,'Fig08_geometry_preservation_and_failure_boundary');csvout('Table07_injection_geometry_results.csv',inj.groupby(['morphology','width_fraction_fwhm','motion'])[['peak_retention','shape_nrmse','motion_rmse_raw']].median().reset_index())
    if 'fig09' in selected:
        # Figure 9: the same local-range rule as Figure 4, shared by all three processing stages within a row.
        bundle=joblib.load(Path(pack['out'])/'全纹理增强门控模型.joblib');enh_crops=[_en_enh_crop(records[r['sample_id']],r,bundle,PAPER_CONTEXT_EXPAND_PX) for r in enhancement_examples];fig,axes=plt.subplots(4,4,figsize=(10.6,8.0));color_scales=[]
        for i,(r,p) in enumerate(zip(enhancement_examples,enh_crops)):
            scale=_en_display_scale(p,['compensated_patch','ungated_patch','limited_patch']);color_scales.append({'morphology':mnames[r['morphology']],'name':r['name'],'instance_id':r['instance_id'],**scale})
            for j,key in enumerate(['compensated_patch','ungated_patch','limited_patch','increment_patch']):
                im9=axes[i,j].imshow(p[key],cmap='magma' if j==3 else 'RdBu_r',norm=Normalize(0,ENHANCEMENT_MAX_INCREMENT) if j==3 else Normalize(scale['minimum'],scale['maximum']),extent=p['extent'],aspect='auto');b=p['box'];axes[i,j].add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,color='#222' if j<3 else '#eee',lw=.7));axes[i,j].set_xlabel('Width direction (pixel)');axes[i,j].set_ylabel((mnames[r['morphology']]+'\n' if j==0 else '')+'Scan direction (pixel)');
                if i==0:axes[i,j].set_title(['Compensated','Ungated enhancement','Constrained enhancement','Added increment'][j],fontsize=8)
                if j==2:fig.colorbar(im9,ax=axes[i,:3].tolist(),fraction=.015,pad=.015,ticks=scale['ticks'],extend='both',label='Depth (raw unit)')
                if j==3:fig.colorbar(im9,ax=axes[i,3],fraction=.045,pad=.025,ticks=np.linspace(0,ENHANCEMENT_MAX_INCREMENT,5),label='Increment (raw unit)')
        save(fig,'Fig09_selected_enhancement_examples');json_write(out/'Fig09_color_limits.json',{'rule':'Same local-range rule as Fig04: independent crop ranges by row, not forced to be symmetric around zero. Compensated, ungated and constrained stages share one range within each row. White is the local display midpoint. Display saturation only; all measurements unchanged.','increment_minimum':0,'increment_maximum':ENHANCEMENT_MAX_INCREMENT,'context_expansion_pixels':PAPER_CONTEXT_EXPAND_PX,'examples':color_scales});csvout('Table08_Fig09_example_sources.csv',pd.DataFrame([{'morphology':mnames[r['morphology']],'sample_id':r['sample_id'],'name':r['name'],'instance_id':r['instance_id'],'bbox_xyxy':r['bbox_xyxy'],'contrast_gain':r['contrast_gain'],'selection':r['selection'],'preview_id':r['preview_id']} for r in enhancement_examples]))
    if 'fig10' in selected:
        # Figure 10 without “all images” wording.
        eb=E[E.role=='bubble'];fig,axes=plt.subplots(2,2,figsize=(8.4,4.9))
        for ax,frame,group,keys,names,title in [(axes[0,0],eb,'morphology',morphs,mnames,'Contrast gain by morphology'),(axes[0,1],eb,'image_interference',levels,lnames,'Contrast gain by interference')]:
            for j,method in enumerate(['ungated','limited']):
                for i,k in enumerate(keys):
                    v=numeric(frame[(frame.method==method)&(frame[group]==k)],'contrast_gain');
                    if len(v):med=np.median(v);ax.errorbar(i+(-.12 if j==0 else .12),med,yerr=[[med-np.quantile(v,.25)],[np.quantile(v,.75)-med]],fmt='o',color=[orange,blue][j],capsize=3,label=['Ungated','Constrained'][j] if i==0 else None)
            ax.set_xticks(range(len(keys)),[names[k] for k in keys]);ax.set_ylabel('Contrast gain (raw unit; median and IQR)');ax.set_title(title);ax.legend(loc='lower right',frameon=False,fontsize=6,borderaxespad=.5);ax.axhline(0,color='#999',lw=.5)
        limited=eb[eb.method=='limited'];pivot=limited.pivot_table(index='morphology',columns='image_interference',values='contrast_gain',aggfunc='median').reindex(index=morphs,columns=levels);nums=limited.pivot_table(index='morphology',columns='image_interference',values='contrast_gain',aggfunc='count').reindex(index=morphs,columns=levels).fillna(0);im10=axes[1,0].imshow(pivot,cmap='YlGnBu',aspect='auto');axes[1,0].set_xticks(range(3),[lnames[x] for x in levels]);axes[1,0].set_yticks(range(4),[mnames[x] for x in morphs]);axes[1,0].set_title('Median constrained gain');
        for i in range(4):
            for j in range(3):
                v=pivot.iloc[i,j];axes[1,0].text(j,i,(f'{v:.2f}\n(n={int(nums.iloc[i,j])})' if np.isfinite(v) else 'No data'),ha='center',va='center',fontsize=6,color='white' if np.isfinite(v) and v>1.1 else '#222')
        fig.colorbar(im10,ax=axes[1,0],shrink=.8);normal=S[(S.kind=='normal')&(S.region=='edge')&np.isclose(S.gain,ENHANCEMENT_GAIN)];dotbox(axes[1,1],normal,'method','increment_mean',['ungated','limited'],{'ungated':'Ungated','limited':'Constrained'},'Normal-edge mean increment (raw unit)',False,True);axes[1,1].set_title('Normal-image edge region');save(fig,'Fig10_stratified_enhancement_and_edge_amplification')
    if 'fig11' in selected:
        # Figure 11: one panel only.
        trade=[]
        for method in ['ungated','limited']:
            for gain in PAPER_GAIN_SWEEP:
                x=S[(S.method==method)&np.isclose(S.gain,gain)];n=x[(x.kind=='normal')&(x.region=='edge')];b=x[x.kind=='bubble_roi'];trade.append({'method':method,'gain':gain,'normal_edge_mean_increment':n.increment_mean.mean(),'bubble_contrast_gain_image_balanced':b.groupby('sample_id').contrast_gain.median().mean()})
        T=pd.DataFrame(trade);fig,ax=plt.subplots(1,1,figsize=(4.8,3.3))
        for method,color,label in [('ungated',orange,'Ungated'),('limited',blue,'Constrained')]:
            q=T[T.method==method];ax.plot(q.normal_edge_mean_increment,q.bubble_contrast_gain_image_balanced,'o-',ms=4,color=color,label=label)
            for _,rr in q.iterrows():
                if method=='limited' and not any(np.isclose(rr.gain,v) for v in (.2,.8,1.6)):continue
                ax.annotate(f'{rr.gain:g}',(rr.normal_edge_mean_increment,rr.bubble_contrast_gain_image_balanced),fontsize=6,xytext=(4,2),textcoords='offset points')
        ax.set_xlabel('Normal-edge mean increment (raw unit)');ax.set_ylabel('Bubble contrast gain (raw unit)');ax.legend(frameon=False,fontsize=7);ax.grid();save(fig,'Fig11_enhancement_tradeoff');csvout('Table09_enhancement_tradeoff.csv',T)
    # English source index and report.
    if selected & {'fig04','fig08'}:source.extend([{'figure':'Fig04/Fig08','selection':'same four examples; median local contrast, sharp-peaked uses flattest adjacent background','sample_id':r['sample_id'],'name':r['name'],'instance_id':r['instance_id'],'bbox_xyxy':r['bbox_xyxy'],'morphology':mnames[r['morphology']]} for r in examples]);
    if 'fig09' in selected:source.extend([{'figure':'Fig09','selection':r['selection'],'sample_id':r['sample_id'],'name':r['name'],'instance_id':r['instance_id'],'bbox_xyxy':r['bbox_xyxy'],'morphology':mnames[r['morphology']],'preview_id':r['preview_id']} for r in enhancement_examples])
    csvout('Figure_source_index.csv',pd.DataFrame(source))
    diagnostics=pd.read_csv(Path(pack['out'])/'逐实例增强未覆盖原因.csv') if (Path(pack['out'])/'逐实例增强未覆盖原因.csv').is_file() else pd.DataFrame()
    html=['<!doctype html><html><meta charset="utf-8"><title>Full-scope experiment: English figures</title><style>body{font:15px/1.6 Arial;max-width:1100px;margin:24px auto;padding:0 24px;color:#233b4d}section{background:#fff;border:1px solid #dce5ea;border-radius:8px;margin:18px 0;padding:16px}body{background:#f4f7f9}img{max-width:100%;height:auto}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #d9e2e8;padding:4px}</style><h1>Full-scope pattern analysis, compensation and constrained enhancement</h1><p>English figure revision for Results 4.1–4.4. The dataset contains 150 defect images, 121 normal images and 214 target instances. Image-level interference labels are Low, Medium and High after manual confirmation. PNG figures use 1000 dpi and are accompanied by vector PDF files.</p>']
    statements=[f'Common RMS reduction (median): {D.common_rms_reduction.median():.1%}.',f'Reliable paired regions: {int(validpaired.shape[0])}; bubble contrast exceeded matched normal contrast in {(validpaired.contrast_difference>0).mean():.1%} of pairs.',f'Constrained enhancement increased local contrast by more than {PAPER_INCREMENT_EPS:g} raw units for {(E[(E.role=="bubble")&(E.method=="limited")].contrast_gain>PAPER_INCREMENT_EPS).mean():.1%} of target instances.',f'Injection peak retention fell as target width increased; this is a known identifiability boundary rather than proof of geometry preservation.']
    html.append('<section><h2>Key findings and limits</h2>'+''.join('<p>'+x+'</p>' for x in statements)+'</section>')
    meanings={'Fig02_common_motion_by_interference':'Common-motion descriptors stratified by image-level interference.','Fig03_representative_band_traces':'Eight bands (1, 4, 7, 10, 13, 16, 19 and 22) use the original categorical palette, thin translucent lines, one shared legend and identical depth limits. Image choices and displayed interference levels follow PAPER_TRACE_EXAMPLES when specified; source filenames and original labels are recorded in Table 4. This figure does not relabel the dataset or impose an amplitude ordering. Right panels restore the original point-and-error-bar presentation: the median and interquartile range across all defect images within the corresponding confirmed interference level (57 Low, 62 Medium, 31 High), using 24-band mismatch at each lag. Points are not connected; error bars describe between-image dispersion, not confidence intervals or uncertainty of the selected left-hand example. These illustrations do not establish separation of the complete populations.','Fig04_morphology_background_profiles':'Four morphology examples: the first three retain median-contrast selection; Sharp-peaked minimizes the adjacent-background 95–5 percentile range among reliable references. Spatial crops are expanded by 100 pixels per side relative to the prior context, clipped at image bounds. Each example uses its own colorbar with evenly spaced ticks. Limits cover the crop 2nd–98th percentiles and the annotation-region 0.5th–99.5th percentiles, rounded outward. White denotes the local display midpoint, not a fixed zero. Colorbar end triangles indicate display saturation; profiles and measurements retain their original values.','Fig05_morphology_contrast_and_scale':'Morphology-wise local contrast and scale responses.','Fig06_edge_response_confusion':'Bubble and edge-response overlap in response, noise and support dimensions.','Fig07_compensation_and_contrast_preservation':'Common-motion suppression and row-wise contrast preservation.','Fig08_geometry_preservation_and_failure_boundary':'Synthetic geometry retention and four real morphology profiles.','Fig09_selected_enhancement_examples':'One selected example per morphology, with source filenames, exact instance IDs and selection rules recorded in Table 8. The current examples were selected by the user from the complete preview gallery (E064, E139, E173 and E193); they are qualitative illustrations, not representative performance estimates. Corresponding compensated/ungated/constrained crops have identical spatial bounds and share one depth scale within each row. The local-range rule is identical to Fig04: no forced zero symmetry, independent ranges between examples, and evenly spaced ticks covering both the robust crop range and the annotation-region range of all three stages. White denotes the local display midpoint. All increment maps use 0–2 raw units. In the selected Irregular example (E173), the expanded crop includes part of another annotated bubble at the left boundary; the black rectangle identifies E173. End triangles indicate display saturation. Compare processing stages within a row; equal colors across different rows need not represent equal depths.','Fig10_stratified_enhancement_and_edge_amplification':'Enhancement gain by morphology/interference and normal-edge amplification.','Fig11_enhancement_tradeoff':'Full-dataset bubble contrast gain versus normal-edge increment across fixed gains. The plotted gain is calculated by taking the median across instances within each image, then averaging images; removal of the axis parenthetical does not change this image-balanced statistic.'}
    for name,meaning in meanings.items():
        if not (figdir/(name+'.png')).exists():continue
        html.append(f'<section><h2>{name.replace("_"," ")}</h2><p>{meaning}</p><a href="Figures/{name}.png"><img src="Figures/{name}.png"></a><p><a href="Figures/{name}.pdf">Vector PDF</a></p></section>')
    csvout('Table10_compensation_by_confirmed_interference.csv',D.groupby('interference')[['common_rms_before','common_rms_after','common_rms_reduction']].agg(['count','median','mean']).reset_index())
    csvout('Table11_enhancement_by_confirmed_interference_and_morphology.csv',E[E.role=='bubble'].groupby(['method','image_interference','morphology'])[['contrast_gain','roi_increment_mean','roi_enhanced_fraction']].agg(['count','median','mean']).reset_index())
    csvout('Table12_morphology_by_confirmed_interference.csv',pd.crosstab(B.morphology,B.image_interference).reindex(index=morphs,columns=levels).reset_index())
    html.append('<section><h2>Dataset composition (Table 1)</h2><p>Dataset counts previously shown in Figure 1 are included in this table. Image counts and instance counts refer to different units and must not be summed. Remaining figure numbers are retained for selective rendering.</p>'+dataset_table.to_html(index=False,escape=True)+'</section>')
    html.append('<section><h2>Tables and source index</h2><p>CSV tables and the exact image selections are available below. Original images and instance labels remain unchanged. The 18 image-level labels were manually confirmed; their JSON revisions and confirmation history are retained.</p></section></html>')
    html.insert(-1,'<section><h2>Download tables</h2>'+''.join('<p><a href="Tables/'+f.name+'">'+f.name+'</a></p>' for f in sorted(tabdir.glob('*.csv')))+'</section>')
    (out/'English_full_scope_report.html').write_text(''.join(html),encoding='utf-8')
    json_write(out/'English_figure_index.json',{'figures':list(meanings),'source_index':'Tables/Figure_source_index.csv','morphology_labels':PAPER_MORPHOLOGY_LABELS,'interference_levels':levels,'selected_examples':source})
    pack['publication_source']=str(PAPER_RENDER_SOURCE)
    json_write(out/'confirmed_interference_counts.json',{'image_counts':D.interference.value_counts().to_dict(),'morphology_labels':PAPER_MORPHOLOGY_LABELS,'updated_figures':sorted(selected-{'fig01'}),'dataset_table_refreshed':True})
    print('English report:',out/'English_full_scope_report.html',flush=True)


def paper_render_run():
    import pandas as pd
    import importlib.util
    source=Path(PAPER_RENDER_SOURCE)
    protocol=json.loads((source/'实验协议与参数.json').read_text(encoding='utf-8'))
    cache=Path(protocol['measurements_cache'])
    if not cache.exists():raise FileNotFoundError('测量缓存不存在，请运行paper_full重新计算后设置PAPER_RENDER_SOURCE；不能生成占位图。')
    pack=json.loads(cache.read_text(encoding='utf-8'))
    images=pd.read_csv(PROJECT_ROOT/'outputs'/'step01_数据准备'/'images.csv').fillna('');labels=dict(zip(images.sample_id,images.interference_level))
    # 只允许用新整图等级重分组；框、形态、图像或目标集合变化必须重算实验。
    current_instances=pd.read_csv(PROJECT_ROOT/'outputs'/'step01_数据准备'/'instances.csv').fillna('').set_index('instance_id')
    old_instances={i['instance_id']:i for r in pack['records'] for i in r['all_instances']}
    if set(current_instances.index)!=set(old_instances):raise ValueError('实例集合已变更，请运行paper_full重新计算。')
    for iid,old in old_instances.items():
        now=current_instances.loc[iid]
        for key in ('bbox_xyxy','morphologies','depth_path','sample_id'):
            if str(now[key])!=str(old[key]):raise ValueError(f'{iid}的{key}已变更，不能复用旧测量；请运行paper_full。')
    invalid=images[~images.interference_level.isin(['low','medium','high'])]
    if len(invalid):raise ValueError('仍有未确认整图干扰等级：'+','.join(invalid.sample_id.tolist()))
    for r in pack['records']:
        if r['kind']=='defect':r['interference']=labels[r['sample_id']]
    for r in pack['globals']:
        if r['kind']=='defect':r['interference']=labels[r['sample_id']]
    for key in ['regions','enhancement']:
        for r in pack[key]:
            if r['sample_id'] in labels:r['image_interference']=labels[r['sample_id']]
            if r.get('source_sample_id') in labels:r['source_interference']=labels[r['source_sample_id']]
    for r in pack['sweep']:
        if r['sample_id'] in labels:r['interference']=labels[r['sample_id']]
    _pf_report_english(pack)
    json_write(Path(PAPER_RENDER_OUTPUT)/'render_provenance.json',{'source_experiment':str(source),'measurement_cache':str(cache),
        'source_model_retrained':False,'changed_data':'18 user-confirmed image-level interference labels; instance geometry and morphology unchanged',
        'image_label_counts':images.interference_level.value_counts().to_dict(),'morphology_display_names':PAPER_MORPHOLOGY_LABELS,
        'requested_figures':PAPER_ONLY_FIGURES,'dpi':PAPER_DPI,'generated_at':datetime.now().isoformat(),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    return Path(PAPER_RENDER_OUTPUT)


ABLATION_VARIANTS = (
    ('no_motion', '移除径向补偿', (0, 1, 1, 1)),
    ('basic_evidence', '基础单向单尺度证据', (1, 0, 1, 1)),
    ('no_reliability', '移除观测可靠度', (1, 1, 0, 1)),
    ('no_gate', '移除最终空间门控', (1, 1, 1, 0)),
    ('full', '完整方法', (1, 1, 1, 1)),
)


def _ablation_records():
    """沿用正式论文快照，并核对当前基准库的划分、深度内容与框。"""
    from collections import Counter
    frozen = json.loads((PAPER_RENDER_SOURCE/'固定数据划分.json').read_text(encoding='utf-8'))
    current, _, _ = _pf_load()
    by_id = {r['sample_id']: r for r in current}
    if len(frozen) != len(by_id) or len(frozen) != len({r['depth_sha256'] for r in frozen}):
        raise ValueError('当前库与冻结数据集数量不一致，或冻结数据含重复深度内容。')
    for r in frozen:
        n = by_id[r['sample_id']]
        for key in ('split', 'kind', 'depth_sha256', 'shape_hw'):
            if r[key] != n[key]:
                raise ValueError(f'{key} 与冻结数据集不一致：{r["sample_id"]}')
        for key in ('instances', 'all_instances'):
            fields = ('instance_id', 'bbox_xyxy', 'morphologies')
            if sorted(tuple(i[k] for k in fields) for i in r[key]) != sorted(tuple(i[k] for k in fields) for i in n[key]):
                raise ValueError(f'标注与冻结数据集不一致：{r["sample_id"]}')
    counts = Counter((r['split'], r['kind']) for r in current)
    if any(r['split'] not in ('train', 'validation', 'test') for r in current):
        raise ValueError('消融数据必须全部具有冻结划分。')
    print('通过原图、深度哈希、标签与历史划分校验：', dict(counts), flush=True)
    return current


def _ablation_tile_starts(length):
    tile = ABLATION_YOLO_TILE
    end = max(0, length-tile)
    step = tile-ABLATION_TILE_OVERLAP
    return sorted(set(range(0, end+1, step)) | {end})


def _ablation_tile_plan(record):
    h, w = ((v+STRIDE-1)//STRIDE for v in record['shape_hw'])
    targets = {i['instance_id'] for i in record['instances']}
    boxes = [([v/STRIDE for v in json.loads(i['bbox_xyxy'])], i['instance_id'] in targets)
             for i in record['all_instances']]
    tile = ABLATION_YOLO_TILE
    tiles = []
    for y in _ablation_tile_starts(h):
        for x in _ablation_tile_starts(w):
            labels = []
            ignored = False
            for (x0,y0,x1,y1), target in boxes:
                a,b,c,d = max(x,x0),max(y,y0),min(x+tile,x1),min(y+tile,y1)
                if a >= c or b >= d:
                    continue
                if not target or (c-a)*(d-b) < .65*(x1-x0)*(y1-y0):
                    ignored = True
                    continue
                labels.append(f'0 {((a+c)/2-x)/tile:.8f} {((b+d)/2-y)/tile:.8f} {(c-a)/tile:.8f} {(d-b)/tile:.8f}')
            tiles.append({'x':x,'y':y,'labels':labels,'supervised':not ignored})
    if record['kind']=='normal':
        picked = np.linspace(0, len(tiles)-1, min(ABLATION_NORMAL_TILES,len(tiles))).round().astype(int)
        selected = set(picked.tolist())
    else:
        selected = {i for i,t in enumerate(tiles) if t['supervised'] and t['labels']}
    return tiles, selected


def _ablation_export_tiles(image, record, index, root, depth_limit, *, inference_only=False, encoded=False):
    import cv2
    tiles, selected = _ablation_tile_plan(record)
    tile = ABLATION_YOLO_TILE
    gray = (image if encoded else np.where(np.isfinite(image),
        1+np.clip((np.nan_to_num(image)/depth_limit+1)*126.5,0,253),0).astype('uint8'))
    for k,t in enumerate(tiles):
        split = record['split']
        if not inference_only and split=='train' and k not in selected:
            continue
        name = f'{index:03d}_{k:02d}'
        raw = gray[t['y']:t['y']+tile,t['x']:t['x']+tile]
        crop = np.zeros((tile,tile),np.uint8)
        crop[:raw.shape[0],:raw.shape[1]] = raw
        file = root/'images'/split/(name+'.png')
        if not cv2.imwrite(str(file),crop,[cv2.IMWRITE_PNG_COMPRESSION,1]):
            raise OSError(f'无法保存裁块 {file}')
        if not inference_only and split!='test':
            labels = t['labels'] if t['supervised'] else []
            (root/'labels'/split/(name+'.txt')).write_text('\n'.join(labels),encoding='ascii')
    return sum(k in selected for k in range(len(tiles)))


def _ablation_prepare(record, index, scratch, variants):
    """按原图提取候选，增强图等中间量只保存在临时目录。"""
    z,_ = read(record['depth_path'])
    packed = {}
    for variant in variants:
        feat = features(z,ablation=variant)
        predictions, labels = detect_split(feat,PROPOSAL_THRESHOLD,PROPOSAL_LOW_RATIO,MIN_PROPOSAL_AREA)
        vectors = region_features(feat,predictions,labels)
        if variant=='no_reliability':
            # 去除评分器中的高频波动和边界距离特征，保留几何与响应特征。
            for vector in vectors:
                for key in ('noise_mean','noise_p90','distance_min','distance_mean','peak_distance'):
                    vector[FEATURE_NAMES.index(key)] = 0.
        if record['split']!='train':
            _,traces = _pa_bands(z)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                before = np.nanmedian(traces,axis=1)
                after = np.nanmedian(traces-feat['common'][:,None],axis=1)
            def rms(a):
                return float(np.sqrt(np.nanmean((a-np.nanmedian(a))**2)))
            reduction = 1-rms(after)/max(rms(before),1e-8)
        else:
            reduction = None
        np.savez(scratch/variant/f'{index:03d}.npz',**{k:feat[k] for k in ('residual','score','amplitude','distance')})
        packed[variant] = {'predictions':predictions,'vectors':vectors,'common_reduction':reduction}
    return packed


def _ablation_iou(a,b):
    lo = np.maximum(a[...,None,:2],b[...,:2])
    hi = np.minimum(a[...,None,2:],b[...,2:])
    inter = np.prod(np.maximum(0,hi-lo),axis=-1)
    aa = np.prod(np.maximum(0,a[...,2:]-a[...,:2]),axis=-1)[...,None]
    bb = np.prod(np.maximum(0,b[...,2:]-b[...,:2]),axis=-1)
    return inter/np.maximum(aa+bb-inter,1e-9)


def _ablation_detector_metrics(records, predictions, threshold):
    matched = total = predicted = correct = image_total = normal_boxes = normal_images = 0
    for record, pred in zip(records,predictions):
        detail = _ablation_image_detail(record,pred,threshold)
        total += detail['targets']
        matched += detail['matched_at_iou_50']
        predicted += detail['evaluated_boxes']
        if detail['targets'] or record['kind']=='normal':
            correct += bool(detail['evaluated_boxes'])==bool(detail['targets'])
            image_total += 1
        if record['kind']=='normal':
            normal_boxes += detail['evaluated_boxes']
            normal_images += 1
    return {'recall':matched/total,'precision':matched/predicted if predicted else 0.,
            'accuracy':correct/image_total,'normal_alerts_per_image':normal_boxes/normal_images,
            'matched':matched,'targets':total,'predicted':predicted,'images_correct':correct,'images_evaluated':image_total}


def _ablation_yolo_predict(model, root, split, records, indices, *, confidence=.01):
    from torchvision.ops import nms
    import torch
    source = root/'images'/split
    plans = {i:_ablation_tile_plan(records[i])[0] for i in indices}
    combined = {i:[] for i in indices}
    results = model.predict(source=str(source),stream=True,imgsz=ABLATION_YOLO_TILE,
                            batch=ABLATION_YOLO_BATCH,device=ABLATION_YOLO_DEVICE,
                            conf=confidence,iou=.50,verbose=False,save=False,max_det=100)
    for result in results:
        i,k = map(int,Path(result.path).stem.split('_'))
        t = plans[i][k]
        pred = result.boxes.data.cpu().numpy()[:,:5].copy()
        pred[:,:4] = STRIDE*(pred[:,:4]+[t['x'],t['y'],t['x'],t['y']])
        h,w = records[i]['shape_hw']
        pred[:,[0,2]] = pred[:,[0,2]].clip(0,w)
        pred[:,[1,3]] = pred[:,[1,3]].clip(0,h)
        combined[i].append(pred[(pred[:,2]>pred[:,0])&(pred[:,3]>pred[:,1])])
    output = []
    for i in indices:
        arr = np.concatenate(combined[i],axis=0)
        ids = nms(torch.from_numpy(arr[:,:4]),torch.from_numpy(arr[:,4]),.45).numpy()
        output.append(arr[ids])
    return output


def _ablation_apply_variant(records, prepared, scratch, out, variant, depth_limit):
    from collections import Counter
    family = 'full' if variant=='no_gate' else variant
    rows = [{**r,**p[family]} for r,p in zip(records,prepared)]
    validation = [r for r in rows if r['split']=='validation']
    if variant=='no_gate':
        bundle = joblib.load(out/'模型'/'full'/'candidate.joblib')
    else:
        models, training_info = create_models(rows)
        model = models[PAPER_ENHANCEMENT_MODEL]
        best,_ = select_threshold(validation,score_rows(validation,model),
                                  np.r_[np.arange(.05,1.,.025),1.000001],NORMAL_ALERT_BUDGET_BALANCED)
        bundle = {'model':model,'threshold':best['threshold'],'selection':best,'training':training_info}
    model_dir = out/'模型'/variant
    model_dir.mkdir(parents=True,exist_ok=True)
    if variant!='no_gate':
        joblib.dump(bundle,model_dir/'candidate.joblib')
    root = scratch/'yolo_data'/variant
    for part in ('train','validation','test'):
        (root/'images'/part).mkdir(parents=True,exist_ok=True)
        (root/'labels'/part).mkdir(parents=True,exist_ok=True)
    roi_values, image_values = [], []
    tile_count = Counter()
    score_lists = score_rows(rows,bundle['model']) if variant!='no_gate' else None
    for index,record in enumerate(rows):
        with np.load(scratch/family/f'{index:03d}.npz') as data:
            feat = {k:data[k] for k in data.files}
        residual = feat['residual']
        valid = np.isfinite(residual)
        if variant=='no_gate':
            increment = np.minimum(ENHANCEMENT_GAIN*np.maximum(feat['amplitude'],0),ENHANCEMENT_MAX_INCREMENT)
            increment[~valid] = 0.
        else:
            _,increment = enhancement_maps(feat,record['predictions'],score_lists[index],bundle['threshold'],
                                           boundary_weight=variant!='no_reliability')
        enhanced = residual + increment
        tile_count[record['split']] += _ablation_export_tiles(enhanced,record,index,root,depth_limit)
        if record['split']!='test':
            continue
        pairs = match_iou(sorted(record['predictions'],key=lambda v:-v['score']),record['instances'],MATCH_IOU)
        covered = {p['gt_index'] for p in pairs}
        blocked = np.zeros(residual.shape,bool)
        for inst in record['all_instances']:
            x0,y0,x1,y1 = _pd_box(json.loads(inst['bbox_xyxy']),residual.shape)
            blocked[y0:y1,x0:x1] = True
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            for j,inst in enumerate(record['instances']):
                box = json.loads(inst['bbox_xyxy'])
                before = _pf_curve(residual,box,blocked)[0]
                after = _pf_curve(enhanced,box,blocked)[0]
                roi_values.append({'sample_id':record['sample_id'],'instance_id':inst['instance_id'],
                    'morphology':json.loads(inst['morphologies'])[0],'on_common_displacement':inst.get('on_common_displacement'),
                    'covered':int(j in covered),'contrast_gain':None if before is None or after is None else after-before})
        edge = valid & (feat['distance']*STRIDE<PATTERN_EDGE_WIDTH_PX)
        image_values.append({'sample_id':record['sample_id'],'kind':record['kind'],
            'common_rms_reduction':record['common_reduction'],'candidates':len(record['predictions']),
            'normal_edge_increment':float(np.mean(increment[edge])) if record['kind']=='normal' and edge.any() else None})
    _pf_csv(model_dir/'test_preprocessing_images.csv',image_values)
    _pf_csv(model_dir/'test_preprocessing_instances.csv',roi_values)
    # YOLO训练内置校验的列表只包含可监督裁块；最终验证/测试预测均扫描全图所有裁块。
    validation_paths = []
    for index,record in enumerate(records):
        if record['split']=='validation':
            validation_paths.extend(str(root/'images'/'validation'/f'{index:03d}_{k:02d}.png')
                for k,t in enumerate(_ablation_tile_plan(record)[0]) if t['supervised'])
    (root/'val.txt').write_text('\n'.join(validation_paths)+'\n',encoding='utf-8')
    json_write(root/'data.yaml',{'path':str(root),'train':'images/train','val':'val.txt','names':{0:'bubble'}})
    cover = lambda selected: sum(r['covered'] for r in selected)/len(selected) if selected else None
    gains = [r['contrast_gain'] for r in roi_values if r['contrast_gain'] is not None]
    normals = [r for r in image_values if r['kind']=='normal']
    summary = {'variant':variant,'common_rms_reduction':float(np.median([r['common_rms_reduction']
                        for r in image_values if r['kind']=='defect'])),
               'candidate_coverage':cover(roi_values),'candidate_instances':len(roi_values),
               'candidate_covered':sum(r['covered'] for r in roi_values),
               'low_relief_coverage':cover([r for r in roi_values if r['morphology']=='broad_shallow']),
               'on_common_coverage':cover([r for r in roi_values if r['on_common_displacement']=='yes']),
               'normal_candidates_per_image':float(np.mean([r['candidates'] for r in normals])),
               'bubble_contrast_gain':float(np.median(gains)), 'bubble_contrast_valid':len(gains),
               'normal_edge_increment':float(np.mean([r['normal_edge_increment'] for r in normals if r['normal_edge_increment'] is not None])),
               'scorer_threshold':bundle['threshold'], 'train_tiles':tile_count['train']}
    return root, summary


def _ablation_train_detect(root, scratch, out, variant, records, weights, *, seed=None, prediction_floor=.01,
                           evaluate_test=True):
    import shutil
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    SETTINGS.update({'sync':False,'runs_dir':str(scratch/'runs'),
                     'datasets_dir':str(scratch/'yolo_data'),'weights_dir':str(weights.parent)})
    torch.set_num_threads(2)
    model = YOLO(str(weights))
    model.train(data=str(root/'data.yaml'),epochs=ABLATION_YOLO_EPOCHS,imgsz=ABLATION_YOLO_TILE,
                batch=ABLATION_YOLO_BATCH,device=ABLATION_YOLO_DEVICE,workers=ABLATION_YOLO_WORKERS,
                project=str(scratch/'runs'),name=variant,exist_ok=True,
                seed=RANDOM_SEED if seed is None else seed,deterministic=True,
                pretrained=True,optimizer='AdamW',lr0=.001,patience=0,amp=False,plots=False,save=True,
                mosaic=0.,mixup=0.,hsv_h=0.,hsv_s=0.,hsv_v=0.,degrees=0.,translate=.05,scale=.10,
                shear=0.,perspective=0.,fliplr=.5,flipud=0.,verbose=False)
    model_dir = out/'模型'/variant
    checkpoint = Path(model.trainer.last)
    if not checkpoint.exists():
        raise FileNotFoundError(f'未生成训练权重：{checkpoint}')
    shutil.copy2(checkpoint,model_dir/'yolo11n_last.pt')
    training_log = checkpoint.parents[1]/'results.csv'
    shutil.copy2(training_log,model_dir/'training.csv')
    training_arguments = checkpoint.parents[1]/'args.yaml'
    if training_arguments.is_file():
        shutil.copy2(training_arguments,model_dir/'training_args.yaml')
    if sum(1 for _ in training_log.open(encoding='utf-8'))-1 != ABLATION_YOLO_EPOCHS:
        raise ValueError(f'{variant} 未完成预定训练轮次。')
    detector = YOLO(str(model_dir/'yolo11n_last.pt'))
    validation_indices = [i for i,r in enumerate(records) if r['split']=='validation']
    test_indices = [i for i,r in enumerate(records) if r['split']=='test']
    validation = [records[i] for i in validation_indices]
    test = [records[i] for i in test_indices]
    predicted_validation = _ablation_yolo_predict(detector,root,'validation',records,validation_indices,
                                                confidence=prediction_floor)
    json_write(model_dir/'yolo_validation_predictions.json',[
        {'sample_id':r['sample_id'],'boxes_xyxy_confidence':p.tolist()}
        for r,p in zip(validation,predicted_validation)])
    curve = [{'threshold':t,**_ablation_detector_metrics(validation,predicted_validation,t)}
             for t in [*(v/100 for v in range(1,100)),1.01]]
    allowed = [v for v in curve if v['normal_alerts_per_image']<=NORMAL_ALERT_BUDGET_BALANCED]
    best = max(allowed,key=lambda r:(r['recall'],r['accuracy'],r['precision'],-r['normal_alerts_per_image'],r['threshold']))
    _pf_csv(model_dir/'yolo_validation_thresholds.csv',curve)
    if not evaluate_test:
        validation_metrics = {'yolo_threshold':best['threshold'],
            'yolo_validation_recall':best['recall'],
            'yolo_validation_normal_alerts_per_image':best['normal_alerts_per_image'],
            'validation_ap50':_comparison_average_precision(validation,predicted_validation,.50)}
        json_write(model_dir/'验证集实测指标.json',validation_metrics)
        del detector,model
        torch.cuda.empty_cache()
        return validation_metrics
    predicted_test = _ablation_yolo_predict(detector,root,'test',records,test_indices,
                                          confidence=prediction_floor)
    json_write(model_dir/'yolo_test_predictions.json',[
        {'sample_id':r['sample_id'],'boxes_xyxy_confidence':p.tolist()} for r,p in zip(test,predicted_test)])
    metrics = _ablation_detector_metrics(test,predicted_test,best['threshold'])
    _pf_csv(model_dir/'yolo_test_by_image.csv',[
        {'sample_id':r['sample_id'],'kind':r['kind'],**_ablation_image_detail(r,p,best['threshold'])}
        for r,p in zip(test,predicted_test)])
    del detector,model
    torch.cuda.empty_cache()
    return {**{'yolo_'+k:v for k,v in metrics.items()},'yolo_threshold':best['threshold'],
            'yolo_validation_recall':best['recall'],'yolo_validation_normal_alerts_per_image':best['normal_alerts_per_image']}


def _ablation_image_detail(record,pred,threshold):
    """按置信度依次一对一匹配；仅命中排除标注的框不计入精确率分母。"""
    targets = np.array([json.loads(i['bbox_xyxy']) for i in record['instances']],dtype=float).reshape(-1,4)
    target_ids = {i['instance_id'] for i in record['instances']}
    ignored = np.array([json.loads(i['bbox_xyxy']) for i in record['all_instances'] if i['instance_id'] not in target_ids],
                       dtype=float).reshape(-1,4)
    boxes = pred[pred[:,4]>=threshold,:4]
    iou = _ablation_iou(boxes,targets)
    ignore_iou = _ablation_iou(boxes,ignored)
    used = set()
    keep = 0
    for j in range(len(boxes)):
        choices = [k for k in np.argsort(-iou[j]) if k not in used and iou[j,k]>=ABLATION_DETECTION_IOU]
        if choices:
            used.add(choices[0])
        elif ignore_iou[j].max(initial=0.)>=ABLATION_DETECTION_IOU and iou[j].max(initial=0.)<ABLATION_DETECTION_IOU:
            continue
        keep += 1
    return {'threshold':threshold,'targets':len(targets),'thresholded_boxes':len(boxes),
            'evaluated_boxes':keep,'matched_at_iou_50':len(used),
            'matched_instance_ids':json.dumps([record['instances'][k]['instance_id'] for k in sorted(used)])}


def _ablation_table(out, summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = ['方案','径向\n补偿','双向多\n尺度证据','观测\n可靠度','空间\n门控','共同起伏\n降幅 ↑','候选\n覆盖率 ↑',
            '气泡\n高差增益 ↑','正常边缘\n新增量 ↓','YOLO\n实例召回 ↑','YOLO\n实例精确 ↑','YOLO\n图像准确 ↑']
    rows = []
    for key,name,flags in ABLATION_VARIANTS:
        s = summaries[key]
        rel = lambda v: f'{v:.2%}'
        edge = s['normal_edge_increment']
        rows.append([name,*('✓' if k else '×' for k in flags),rel(s['common_rms_reduction']),rel(s['candidate_coverage']),
            f'{s["bubble_contrast_gain"]:.2f}',f'{edge:.2e}' if 0<edge<.01 else f'{edge:.2f}',
            rel(s['yolo_recall']),rel(s['yolo_precision']),rel(s['yolo_accuracy'])])
    with (out/'消融实验总表.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow([v.replace('\n','') for v in cols])
        writer.writerows(rows)
    labels = ['Variant','Radial\ncomp.','Multi-scale\nevidence','Reliability','Spatial\ngate','Common RMS\nreduction ↑',
              'Candidate\ncoverage ↑','Bubble\ngain ↑','Normal edge\nincrement ↓','YOLO\nrecall ↑','YOLO\nprecision ↑','Image\naccuracy ↑']
    variants = ['No compensation','Single-direction, single scale','No reliability constraints','No spatial gate','Full method']
    rows = [[name,*row[1:]] for name,row in zip(variants,rows)]
    fig,ax = plt.subplots(figsize=(11.7,2.66))
    ax.axis('off')
    tab = ax.table(cellText=rows,colLabels=labels,loc='center',cellLoc='center',bbox=(.003,.08,.994,.84),
                   colWidths=[.17,.063,.075,.063,.063,.079,.079,.081,.083,.078,.079,.09])
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    for (r,c),cell in tab.get_celld().items():
        cell.set_linewidth(.45)
        cell.set_edgecolor('#d3dce3')
        cell.set_facecolor('#e6eef5' if r==0 else ('#e1f1ec' if r==len(rows) else ('#f5f8fa' if r%2==0 else 'white')))
        if r in (0,len(rows)):cell.set_text_props(weight='bold')
        if r and 1<=c<=4:cell.set_text_props(color='#087c6a' if rows[r-1][c]=='✓' else '#ad423d',fontfamily='DejaVu Sans')
    ax.text(.004,.025,'Same test split  |  Candidate IoU ≥ 0.10  |  YOLO matching IoU ≥ 0.50  |  Gain and increment in raw depth units',
            transform=ax.transAxes,fontsize=6.7,color='#425668',va='center')
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    fig.savefig(out/'消融实验总图.png',dpi=1000,bbox_inches='tight',pad_inches=.05)
    fig.savefig(out/'消融实验总图.pdf',bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


def _ablation_test_report(out, records, summaries, protocol):
    from collections import Counter
    test = [r for r in records if r['split']=='test']
    counts = Counter((r['split'],r['kind']) for r in records)
    lines = ['# 实验一：模块消融与 YOLO11n 检测', '',
        '沿用实验一的原图级冻结划分，逐图核对深度文件 SHA-256、实例框、样本归属及历史划分。'
        '同一原图的所有实例和裁块只进入同一集合。深度图为唯一模型输入。', '',
        '| 集合 | 缺陷图 | 正常图 | 气泡实例 |',
        '|---|---:|---:|---:|']
    for s in ('train','validation','test'):
        lines.append(f'| {s} | {counts[s,"defect"]} | {counts[s,"normal"]} | {protocol["target_instances"][s]} |')
    lines.extend(['',
        f'五组分别从同一个 COCO 预训练 YOLO11n 检查点开始，以 AdamW（初始学习率 0.001）训练 '
        f'{protocol["epochs"]} 轮，批量 {protocol["batch"]}，随机种子 {protocol["seed"]}。'
        f'训练使用 {summaries["full"]["train_tiles"]} 个相同坐标的 {protocol["imgsz"]}×{protocol["imgsz"]} 裁块。'
        f'裁块重叠 {protocol["overlap"]} 个分析格点，分析网格按 {protocol["stride"]}×{protocol["stride"]} 原始像素取块中位数。'
        f'各组使用完整方法训练集残差确定的固定深度量程 ±{protocol["depth_abs_limit_from_training"]:.3f}，缺测编码为 0。'
        '训练使用包含目标的监督裁块和正常负裁块，跳过含排除标注或严重截断目标的监督裁块。'
        '验证与测试逐原图滑窗预测，将框映回原图并按 IoU 0.45 去重。', '',
        '候选评分器在训练集拟合，门控评分阈值按相同验证规则校准。'
        'YOLO 使用最后一轮权重，各组在验证集正常图平均报警不超过 1 框/图的约束下选最高召回阈值，冻结后评价测试集。'
        '测试正常图的实际报警水平同时列出。'
        '候选覆盖按 IoU≥0.10 一对一计算，YOLO 实例召回与精确率按 IoU≥0.50 一对一匹配。'
        '图像准确率以有无报警判定。高差和平均新增量以设备原始深度单位计。', '',
        '关闭补偿时在未补偿深度上独立估计列基形。'
        f'基础证据采用胎宽方向单对比和固定 {ABLATION_REFERENCE_SCALE[0]*STRIDE}×{ABLATION_REFERENCE_SCALE[1]*STRIDE} 原始像素尺度。'
        '关闭可靠度时保留缺测掩膜，撤去噪声归一化、支持度筛选和边界距离加权，评分器同时去掉对应波动及距离特征。'
        '关闭门控时共用完整组的证据图和候选，其余各组采用相同增益及硬上限。', '',
        '| 方案 | YOLO 匹配/真值 | 实例精确率 | 图像判对 | 测试正常图平均报警 | YOLO 低隆起召回 | YOLO 叠加共同起伏召回 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for key,name,_ in ABLATION_VARIANTS:
        s = summaries[key]
        folder = out/'模型'/key
        saved = json.loads((folder/'yolo_test_predictions.json').read_text(encoding='utf-8'))
        by_id = {r['sample_id']:np.asarray(r['boxes_xyxy_confidence'],dtype=float).reshape(-1,5) for r in saved}
        preds = [by_id[r['sample_id']] for r in test]
        checked = _ablation_detector_metrics(test,preds,s['yolo_threshold'])
        for field in ('recall','precision','accuracy','matched','targets'):
            if not np.isclose(checked[field],s['yolo_'+field]):
                raise ValueError(f'{key} 测试指标重复计算不一致：{field}')
        details = [{'sample_id':r['sample_id'],'kind':r['kind'],**_ablation_image_detail(r,p,s['yolo_threshold'])}
                    for r,p in zip(test,preds)]
        _pf_csv(folder/'yolo_test_by_image.csv',details)
        matched = {k for item in details for k in json.loads(item['matched_instance_ids'])}
        all_instances = [i for r in test for i in r['instances']]
        def subgroup(rule):
            group = [i for i in all_instances if rule(i)]
            n = sum(i['instance_id'] in matched for i in group)
            return f'{n}/{len(group)} ({n/len(group):.2%})' if group else '无样本'
        low = subgroup(lambda i:json.loads(i['morphologies'])==['broad_shallow'])
        common = subgroup(lambda i:i.get('on_common_displacement')=='yes')
        lines.append(f'| {name} | {s["yolo_matched"]}/{s["yolo_targets"]} | {s["yolo_precision"]:.2%} | '
                     f'{s["yolo_images_correct"]}/{s["yolo_images_evaluated"]} | {s["yolo_normal_alerts_per_image"]:.2f} | {low} | {common} |')
    lines.extend(['','上述检测结果基于一个固定划分和一个训练种子。模块贡献应结合候选覆盖、'
                  '整图检测表现及测试正常图实际报警数量解读。'])
    (out/'实验设置与测试核验.md').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')


def paper_ablation_run():
    import os
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    from threadpoolctl import threadpool_limits
    from collections import Counter
    records = _ablation_records()
    out = PAPER_OUTPUT.parent/'模块消融与YOLO'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    ablation_variants = ('full','no_motion','basic_evidence','no_reliability')
    if ABLATION_REFERENCE_SCALE not in SCALES:
        raise ValueError('单尺度对照必须使用尺度库中的一个尺度。')
    if not 0 <= ABLATION_TILE_OVERLAP < ABLATION_YOLO_TILE or ABLATION_YOLO_TILE%32:
        raise ValueError('裁块宽须为32的倍数，且重叠须小于裁块宽。')
    frozen_membership = [{k:r[k] for k in ('sample_id','split','kind','depth_sha256','depth_path','shape_hw')} |
                         {'target_instances':len(r['instances'])} for r in records]
    json_write(out/'固定数据划分.json',frozen_membership)
    base_scratch = Path(tempfile.gettempdir())/'tire_paper_ablation'
    base_scratch.mkdir(exist_ok=True)
    config_path = base_scratch/'Ultralytics'
    config_path.mkdir(exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(base_scratch)
    os.environ.setdefault('WANDB_MODE','disabled')
    scratch = Path(tempfile.mkdtemp(prefix='run_',dir=base_scratch))
    weights = base_scratch/ABLATION_YOLO_WEIGHTS
    if not weights.exists():
        from ultralytics.utils.downloads import attempt_download_asset
        attempt_download_asset(str(weights))
    if not weights.is_file():
        raise FileNotFoundError(f'YOLO 初始化权重不存在：{weights}')
    print(f'正式结果目录：{out}',flush=True)
    for variant in ablation_variants:
        (scratch/variant).mkdir()
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=ABLATION_PREP_WORKERS) as pool:
        pending = [pool.submit(_ablation_prepare,r,i,scratch,ablation_variants) for i,r in enumerate(records)]
        prepared = []
        for future in pending:
            prepared.append(future.result())
            if len(prepared)%20==0 or len(prepared)==len(records):
                print(f'预处理原图 {len(prepared)}/{len(records)}，每图四种证据设置',flush=True)
    train_samples = []
    for i,r in enumerate(records):
        if r['split']=='train':
            with np.load(scratch/'full'/f'{i:03d}.npz') as f:data = np.abs(f['residual'][::8,::8])
            train_samples.append(data[np.isfinite(data)])
    depth_limit = max(ENHANCEMENT_MAX_INCREMENT,float(np.quantile(np.concatenate(train_samples),.995)))
    protocol = {'source_split':str(PAPER_RENDER_SOURCE/'固定数据划分.json'),
        'images':dict(Counter(r['split'] for r in records)),
        'target_instances':{k:sum(len(r['instances']) for r in records if r['split']==k)
                            for k in ('train','validation','test')},
        'image_and_content_hash_leakage':False,'initial_checkpoint':weights.name,
        'initial_checkpoint_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
        'depth_abs_limit_from_training':depth_limit,'epochs':ABLATION_YOLO_EPOCHS,'imgsz':ABLATION_YOLO_TILE,
        'stride':STRIDE,'overlap':ABLATION_TILE_OVERLAP,'batch':ABLATION_YOLO_BATCH,'seed':RANDOM_SEED,
        'candidate_iou':MATCH_IOU,'detection_iou':ABLATION_DETECTION_IOU,
        'reference_scale_xy_analysis':list(ABLATION_REFERENCE_SCALE),
        'candidate_seed_threshold':PROPOSAL_THRESHOLD,
        'raw_depth_is_only_input':True,
        'val_normal_alert_budget':NORMAL_ALERT_BUDGET_BALANCED,'enhancement_gain':ENHANCEMENT_GAIN,
        'enhancement_cap':ENHANCEMENT_MAX_INCREMENT}
    json_write(out/'实验协议.json',protocol)
    summaries = {}
    for variant in ('full','no_gate','no_motion','basic_evidence','no_reliability'):
        print(f'开始 {variant} 的候选评分、增强及 YOLO 训练。',flush=True)
        root,summary = _ablation_apply_variant(records,prepared,scratch,out,variant,depth_limit)
        summary.update(_ablation_train_detect(root,scratch,out,variant,records,weights))
        summaries[variant] = summary
        json_write(out/'已完成组实测指标.json',summaries)
        print(f'完成 {variant}：{summary}',flush=True)
    if len({s['train_tiles'] for s in summaries.values()})!=1:
        raise ValueError('各组训练裁块数不同。')
    if summaries['full']['candidate_covered']!=summaries['no_gate']['candidate_covered']:
        raise ValueError('最终门控不应影响前级候选。')
    _pf_csv(out/'消融实验指标明细.csv',[summaries[key] for key,_,_ in ABLATION_VARIANTS])
    _ablation_table(out,summaries)
    _ablation_test_report(out,records,summaries,protocol)
    resolved = scratch.resolve(strict=True)
    if resolved.parent != base_scratch.resolve() or not resolved.name.startswith('run_'):
        raise ValueError(f'临时目录范围校验失败：{resolved}')
    shutil.rmtree(resolved)
    return out


def _ablation_recall_tiles(root, index, record, scorers, depth_limit):
    z, _ = read(record['depth_path'])
    for key in ('full', 'no_motion', 'basic_evidence', 'no_reliability'):
        feat = features(z, ablation=key)
        predictions, labels = detect_split(feat, PROPOSAL_THRESHOLD, PROPOSAL_LOW_RATIO, MIN_PROPOSAL_AREA)
        vectors = region_features(feat, predictions, labels)
        if key == 'no_reliability':
            excluded = [FEATURE_NAMES.index(name) for name in
                        ('noise_mean', 'noise_p90', 'distance_min', 'distance_mean', 'peak_distance')]
            for vector in vectors:
                for column in excluded:
                    vector[column] = 0.
        bundle = scorers[key]
        scored = score_rows([{'vectors':vectors}], bundle['model'])[0]
        _, increment = enhancement_maps(feat, predictions, scored, bundle['threshold'],
                                        boundary_weight=key!='no_reliability')
        residual = feat['residual']
        _ablation_export_tiles(residual+increment, record, index, root/key, depth_limit, inference_only=True)
        if key == 'full':
            direct = np.minimum(ENHANCEMENT_GAIN*np.maximum(feat['amplitude'],0), ENHANCEMENT_MAX_INCREMENT)
            direct[~np.isfinite(residual)] = 0.
            _ablation_export_tiles(residual+direct, record, index, root/'no_gate', depth_limit, inference_only=True)


def paper_recall_run():
    """使用冻结模型和阈值，统计全部缺陷原图中的气泡实例召回。"""
    import os
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    from threadpoolctl import threadpool_limits
    source = ABLATION_RECALL_SOURCE
    protocol = json.loads((source/'实验协议.json').read_text(encoding='utf-8'))
    summaries = json.loads((source/'已完成组实测指标.json').read_text(encoding='utf-8'))
    expected = {'imgsz':ABLATION_YOLO_TILE, 'overlap':ABLATION_TILE_OVERLAP, 'stride':STRIDE,
                'batch':ABLATION_YOLO_BATCH, 'detection_iou':ABLATION_DETECTION_IOU,
                'enhancement_gain':ENHANCEMENT_GAIN, 'enhancement_cap':ENHANCEMENT_MAX_INCREMENT}
    if any(protocol[k]!=value for k,value in expected.items()):
        raise ValueError('当前参数与保存的 YOLO 实验协议不一致。')
    if CORE_FINGERPRINT != 'ad822787d52ea8a36e4751d7ffa5b56ac84d859f5a41af17df2d04633df9d951' or ABLATION_REFERENCE_SCALE!=(8,8):
        raise ValueError('训练版预处理参数已改变，请恢复实验一的冻结算法设置。')
    records = _ablation_records()
    old_manifest = json.loads((source/'固定数据划分.json').read_text(encoding='utf-8'))
    fields = ('split','kind','depth_sha256','shape_hw')
    current = {r['sample_id']:(*(r[k] for k in fields),len(r['instances'])) for r in records}
    old = {r['sample_id']:(*(r[k] for k in fields),r['target_instances']) for r in old_manifest}
    if current != old:
        raise ValueError('原图或归属与训练时冻结快照不一致。')
    base = Path(tempfile.gettempdir())/'tire_paper_ablation'
    (base/'Ultralytics').mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(base)
    os.environ.setdefault('WANDB_MODE','disabled')
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    torch.set_num_threads(2)
    SETTINGS.update({'sync':False})
    parts = ('train','validation','test')
    groups = {s:[i for i,r in enumerate(records) if r['split']==s and r['instances']] for s in parts}
    scorers = {key:joblib.load(source/'模型'/key/'candidate.joblib')
               for key,_,_ in ABLATION_VARIANTS if key!='no_gate'}
    out = source/'全库实例召回'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    print(f'全库实例召回输出：{out}',flush=True)
    with tempfile.TemporaryDirectory(prefix='recall_',dir=base) as path:
        scratch = Path(path)
        for key,_,_ in ABLATION_VARIANTS:
            for s in parts:
                (scratch/key/'images'/s).mkdir(parents=True)
        indices = [i for s in parts for i in groups[s]]
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=ABLATION_PREP_WORKERS) as pool:
            tasks = (pool.submit(_ablation_recall_tiles,scratch,i,records[i],scorers,
                                 protocol['depth_abs_limit_from_training']) for i in indices)
            futures = list(tasks)
            for n,future in enumerate(futures,1):
                future.result()
                if n%20==0 or n==len(futures):
                    print(f'准备全图裁块 {n}/{len(futures)}',flush=True)
        rows, details = [], []
        for key,name,_ in ABLATION_VARIANTS:
            detector = YOLO(str(source/'模型'/key/'yolo11n_last.pt'))
            threshold = summaries[key]['yolo_threshold']
            row = {'方案':name,'模型':key,'冻结置信度阈值':threshold}
            for s in parts:
                group = groups[s]
                preds = _ablation_yolo_predict(detector,scratch/key,s,records,group)
                checks = [{'模型':key,'sample_id':records[i]['sample_id'],'集合':s,
                           **_ablation_image_detail(records[i],pred,threshold)} for i,pred in zip(group,preds)]
                details.extend(checks)
                hits = sum(r['matched_at_iou_50'] for r in checks)
                total = sum(r['targets'] for r in checks)
                if total != protocol['target_instances'][s]:
                    raise ValueError(f'{key} {s} 实例总数与冻结快照不一致。')
                if s == 'test' and hits != summaries[key]['yolo_matched']:
                    raise ValueError(f'{key} 未复现原始测试实例匹配数：{hits}。')
                row.update({f'{s}_检出':hits, f'{s}_实例':total, f'{s}_召回率':hits/total})
            hits = sum(row[f'{s}_检出'] for s in parts)
            total = sum(row[f'{s}_实例'] for s in parts)
            row.update({'全库_检出':hits,'全库_实例':total,'全库_召回率':hits/total})
            rows.append(row)
            print(row,flush=True)
            del detector
        _pf_csv(out/'全库实例召回汇总.csv',rows)
        _pf_csv(out/'逐图实例匹配.csv',details)
    json_write(out/'评价口径.json',{'source':str(source),'retrained':False,'threshold_changed':False,
               'iou':ABLATION_DETECTION_IOU,'group_has_target_images':{s:len(groups[s]) for s in parts},
               'target_instances':protocol['target_instances'],'test_match_counts_reproduced':True,
               'overall':'各集合匹配实例数相加后除以全库实例总数。训练与验证计入全库，因此是样本内外的汇总。'})
    return out


COMPARISON_METHODS = (
    ('raw', 'Raw depth'),
    ('median', 'Median filtering'),
    ('row_median', 'Row-median compensation'),
    ('pca', 'PCA compensation'),
    ('rpca', 'RPCA'),
    ('clahe', 'Row median + CLAHE'),
    ('unsharp', 'Row median + unsharp masking'),
    ('full', 'Proposed method'),
)


def _comparison_rpca(centered):
    """PCP的inexact ALM求解；列中位数填补缺测供分解，输出恢复原掩膜。"""
    from scipy.linalg import svd
    valid = np.isfinite(centered)
    columns = np.flatnonzero(valid.any(axis=0))
    if not len(columns):
        raise ValueError('RPCA输入没有有效列。')
    left, right = int(columns[0]), int(columns[-1])+1
    matrix = np.nan_to_num(centered[:, left:right]).astype(np.float64)
    u, singular, vt = svd(matrix, full_matrices=False, check_finite=False)
    frobenius = float(np.linalg.norm(matrix))
    if frobenius == 0:
        return centered.copy(), {'iterations':0, 'relative_residual':0., 'rank':0, 'converged':True}
    lam = COMPARISON_RPCA_LAMBDA_SCALE/np.sqrt(max(matrix.shape))
    spectral = float(singular[0])
    dual = matrix/max(spectral, np.max(np.abs(matrix))/lam)
    mu = 1.25/spectral
    mu_max = mu*1e7
    low_rank = np.zeros_like(matrix)
    sparse = np.zeros_like(matrix)
    error = np.inf
    for iteration in range(1, COMPARISON_RPCA_MAX_ITERATIONS+1):
        u, singular, vt = svd(matrix-sparse+dual/mu, full_matrices=False, check_finite=False)
        rank = int(np.sum(singular > 1/mu))
        low_rank = (u[:, :rank]*(singular[:rank]-1/mu)) @ vt[:rank]
        temporary = matrix-low_rank+dual/mu
        sparse = np.sign(temporary)*np.maximum(np.abs(temporary)-lam/mu, 0.)
        residual = matrix-low_rank-sparse
        error = float(np.linalg.norm(residual)/frobenius)
        if error < COMPARISON_RPCA_TOLERANCE:
            break
        dual += mu*residual
        mu = min(mu*1.5, mu_max)
    output = np.full_like(centered, np.nan)
    output[:, left:right] = sparse.astype('float32')
    output[~valid] = np.nan
    return output, {'iterations':iteration, 'relative_residual':error,
                    'rank':rank, 'converged':bool(error < COMPARISON_RPCA_TOLERANCE)}


def _comparison_baselines(z):
    from scipy.linalg import svd
    valid = np.isfinite(z)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        centered = z-np.nanmedian(z, axis=0)
        row_median = centered-np.nanmedian(centered, axis=1)[:, None]
        row_median -= np.nanmedian(row_median, axis=0)
        radius = COMPARISON_MEDIAN_SIZE//2
        padded = np.pad(z, radius, constant_values=np.nan)
        windows = np.lib.stride_tricks.sliding_window_view(
            padded, (COMPARISON_MEDIAN_SIZE, COMPARISON_MEDIAN_SIZE))
        median = np.nanmedian(windows, axis=(-2, -1)).astype('float32')
    median[~valid] = np.nan
    filled = np.nan_to_num(centered).astype('float64')
    u, singular, vt = svd(filled, full_matrices=False, check_finite=False)
    rank = COMPARISON_PCA_RANK
    pca = centered-((u[:, :rank]*singular[:rank]) @ vt[:rank]).astype('float32')
    rpca, diagnostic = _comparison_rpca(centered)
    gaussian_weight = gaussian_filter(valid.astype('float32'), COMPARISON_UNSHARP_SIGMA)
    gaussian_sum = gaussian_filter(np.nan_to_num(row_median), COMPARISON_UNSHARP_SIGMA)
    background = np.divide(gaussian_sum, gaussian_weight,
                           out=np.zeros_like(row_median), where=gaussian_weight > 1e-6)
    unsharp = row_median+COMPARISON_UNSHARP_GAIN*(row_median-background)
    output = {'raw':z, 'median':median, 'row_median':row_median,
              'pca':pca, 'rpca':rpca, 'unsharp':unsharp}
    return {key:np.where(valid, value, np.nan).astype('float32')
            for key,value in output.items()}, diagnostic


def _comparison_prepare(record, index, scratch):
    # 与消融共用完整方法的候选生成、训练评分和增强逻辑。
    full = _ablation_prepare(record, index, scratch, ('full',))
    z, _ = read(record['depth_path'])
    baseline, diagnostic = _comparison_baselines(z)
    for key, image in baseline.items():
        np.savez(scratch/key/f'{index:03d}.npz', image=image)
    return {'full':full['full'], 'rpca':diagnostic}


def _comparison_image(scratch, method, index):
    family = 'row_median' if method=='clahe' else method
    with np.load(scratch/family/f'{index:03d}.npz') as archive:
        return archive['image']


def _comparison_encoding(image, method, coding):
    import cv2
    valid = np.isfinite(image)
    normalized = (np.nan_to_num(image, nan=coding['center'])-coding['center'])/coding['limit']
    gray = np.where(valid, 1+np.clip((normalized+1)*126.5, 0, 253), 0).astype('uint8')
    if method!='clahe':
        return gray
    # 在有效区域外接矩形中做CLAHE；内部空洞用最近有效点临时填充，最后恢复无效掩膜。
    ys, xs = np.where(valid)
    y0, y1, x0, x1 = ys.min(), ys.max()+1, xs.min(), xs.max()+1
    crop = gray[y0:y1, x0:x1].copy()
    mask = valid[y0:y1, x0:x1]
    if not mask.all():
        nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        crop[~mask] = crop[tuple(nearest[:, ~mask])]
    operator = cv2.createCLAHE(clipLimit=COMPARISON_CLAHE_CLIP,
                               tileGridSize=COMPARISON_CLAHE_GRID)
    equalized = operator.apply(crop)
    gray[y0:y1, x0:x1] = np.where(mask, 1+equalized.astype('float32')*(253/255), 0).astype('uint8')
    return gray


def _comparison_coding(records, scratch, method):
    if method=='clahe':
        return {**_comparison_coding(records, scratch, 'row_median'), 'clahe_after_encoding':True}
    samples = []
    for i,record in enumerate(records):
        if record['split']=='train':
            values = _comparison_image(scratch, method, i)[::8, ::8]
            samples.append(values[np.isfinite(values)])
    values = np.concatenate(samples)
    # 原始/去噪深度只减训练库的全局常数，保留逐图高度及所有空间结构。
    center = float(np.median(values)) if method in ('raw','median') else 0.
    limit = max(ENHANCEMENT_MAX_INCREMENT,
                float(np.quantile(np.abs(values-center), COMPARISON_DEPTH_QUANTILE)))
    return {'center':center, 'limit':limit, 'training_quantile':COMPARISON_DEPTH_QUANTILE,
            'training_values':len(values), 'clahe_after_encoding':method=='clahe'}


def _comparison_export(records, scratch, method, coding):
    root = scratch/'yolo_data'/method
    for part in ('train','validation','test'):
        (root/'images'/part).mkdir(parents=True, exist_ok=True)
        (root/'labels'/part).mkdir(parents=True, exist_ok=True)
    count = 0
    validation_paths = []
    for i,record in enumerate(records):
        image = _comparison_image(scratch, method, i)
        encoded = _comparison_encoding(image, method, coding)
        selected = _ablation_export_tiles(encoded, record, i, root, 1., encoded=True)
        if record['split']=='train':
            count += selected
        if record['split']=='validation':
            validation_paths.extend(str(root/'images'/'validation'/f'{i:03d}_{k:02d}.png')
                for k,tile in enumerate(_ablation_tile_plan(record)[0]) if tile['supervised'])
    (root/'val.txt').write_text('\n'.join(validation_paths)+'\n', encoding='utf-8')
    json_write(root/'data.yaml', {'path':str(root), 'train':'images/train',
                                 'val':'val.txt', 'names':{0:'bubble'}})
    return root, count


def _comparison_average_precision(records, predictions, match_iou):
    """整图去重后一类目标的101点插值AP；逐图置信度降序一对一匹配。"""
    scores, correct = [], []
    total = sum(len(record['instances']) for record in records)
    for record,predicted in zip(records,predictions):
        targets = np.array([json.loads(i['bbox_xyxy']) for i in record['instances']]).reshape(-1,4)
        target_ids = {i['instance_id'] for i in record['instances']}
        ignored = np.array([json.loads(i['bbox_xyxy']) for i in record['all_instances']
                            if i['instance_id'] not in target_ids]).reshape(-1,4)
        predicted = predicted[np.argsort(-predicted[:,4], kind='stable')]
        overlap = _ablation_iou(predicted[:,:4], targets)
        excluded = _ablation_iou(predicted[:,:4], ignored)
        used = set()
        for j,box in enumerate(predicted):
            choices = [k for k in np.argsort(-overlap[j]) if k not in used and overlap[j,k]>=match_iou]
            if choices:
                used.add(choices[0])
            elif excluded[j].max(initial=0.)>=match_iou and overlap[j].max(initial=0.)<match_iou:
                continue
            scores.append(box[4])
            correct.append(bool(choices))
    if not scores:
        return 0.
    order = np.argsort(-np.array(scores), kind='stable')
    true_positive = np.cumsum(np.array(correct, dtype=float)[order])
    recall = true_positive/max(total, 1)
    precision = true_positive/np.arange(1, len(scores)+1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.mean([envelope[recall>=r].max(initial=0.) for r in np.linspace(0,1,101)]))


def _comparison_evaluate(records, out, method, seed, summary):
    model_dir = out/'模型'/f'{method}_s{seed}'
    test = [r for r in records if r['split']=='test']
    saved = json.loads((model_dir/'yolo_test_predictions.json').read_text(encoding='utf-8'))
    by_id = {r['sample_id']:np.array(r['boxes_xyxy_confidence'], dtype=float).reshape(-1,5) for r in saved}
    predictions = [by_id[r['sample_id']] for r in test]
    ap = [_comparison_average_precision(test, predictions, t) for t in np.arange(.5, .96, .05)]
    summary = {'method':method, 'seed':seed, **summary, 'ap50':ap[0], 'ap50_95':float(np.mean(ap))}
    instance_rows = []
    for record,predicted in zip(test,predictions):
        detail = _ablation_image_detail(record, predicted, summary['yolo_threshold'])
        matched = set(json.loads(detail['matched_instance_ids']))
        for instance in record['instances']:
            instance_rows.append({'sample_id':record['sample_id'], 'filename':Path(record['depth_path']).name,
                'instance_id':instance['instance_id'], 'morphology':json.loads(instance['morphologies'])[0],
                'interference':record['interference'], 'detected':int(instance['instance_id'] in matched)})
    _pf_csv(model_dir/'test_instances.csv', instance_rows)
    grouped = []
    for dimension,categories in (('morphology',PAPER_MORPHOLOGIES),('interference',('low','medium','high'))):
        for category in categories:
            rows = [r for r in instance_rows if r[dimension]==category]
            count = sum(r['detected'] for r in rows)
            grouped.append({'method':method, 'seed':seed, 'dimension':dimension, 'category':category,
                            'matched':count, 'targets':len(rows), 'recall':count/len(rows) if rows else None})
    _pf_csv(model_dir/'test_subgroups.csv', grouped)
    curve = [{'threshold':float(t), **_ablation_detector_metrics(test, predictions, float(t))}
             for t in np.r_[COMPARISON_PREDICTION_FLOOR, np.arange(.01,1.,.01), 1.01]]
    _pf_csv(model_dir/'test_threshold_curve.csv', curve)
    json_write(model_dir/'实测指标.json', summary)
    return summary


def _comparison_figures(out, summaries):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#667085','#9AA5B1','#4C78A8','#72B7B2','#B279A2','#E6A23C','#59A14F','#D1495B']
    names = dict(COMPARISON_METHODS)
    frame = pd.DataFrame(summaries)
    fields = ('yolo_precision','yolo_recall','ap50','ap50_95','yolo_normal_alerts_per_image')
    aggregated = []
    for key,name in COMPARISON_METHODS:
        rows = frame[frame.method==key]
        if len(rows)!=len(COMPARISON_SEEDS):
            raise ValueError(f'{key}随机种子结果不完整。')
        row = {'method':key, 'Method':name, 'runs':len(rows)}
        for field in fields:
            row[field+'_mean'] = float(rows[field].mean())
            row[field+'_std'] = float(rows[field].std(ddof=1)) if len(rows)>1 else 0.
        aggregated.append(row)
    _pf_csv(out/'对比实验汇总.csv', aggregated)
    english = []
    for row in aggregated:
        values = {'Method':row['Method']}
        for field,label in zip(fields,('Precision (%)','Recall (%)','AP50 (%)','AP50-95 (%)','FP / normal image')):
            factor = 1 if field==fields[-1] else 100
            values[label] = f"{row[field+'_mean']*factor:.2f} ± {row[field+'_std']*factor:.2f}"
        english.append(values)
    _pf_csv(out/'Table10_Preprocessing_comparison.csv', english)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.facecolor':'white'}):
        fig,axes = plt.subplots(1,3, figsize=(10.8,3.3))
        labels = ['Raw','Median','Row median','PCA','RPCA','+ CLAHE','+ Unsharp','Proposed']
        for ax,field,title in zip(axes,('yolo_recall','ap50','yolo_normal_alerts_per_image'),
                                  ('Instance recall','AP at IoU = 0.50','Normal-image false alarms')):
            factor = 1 if field==fields[-1] else 100
            means = [r[field+'_mean']*factor for r in aggregated]
            errors = [r[field+'_std']*factor for r in aggregated]
            # 百分比及误报率有自然边界；表格保留完整SD，图中区间截在有效范围。
            lower = np.minimum(errors,means)
            upper = np.minimum(errors,100-np.array(means)) if factor==100 else errors
            ax.bar(np.arange(8),means,yerr=np.array([lower,upper]),color=colors,width=.7,capsize=2)
            ax.set_xticks(np.arange(8),labels,rotation=50,ha='right')
            ax.set_ylabel('False positives / image' if factor==1 else 'Percentage (%)')
            ax.set_title(title,fontsize=10)
            ax.grid(axis='y',alpha=.18)
            ax.set_axisbelow(True)
        fig.tight_layout(pad=.7)
        fig.savefig(out/'Fig12_Detection_comparison.png',dpi=PAPER_DPI)
        fig.savefig(out/'Fig12_Detection_comparison.pdf')
        plt.close(fig)
        fig,ax = plt.subplots(figsize=(6.6,4.0))
        x = np.linspace(0,2.,201)
        froc_rows = []
        for (key,name),color in zip(COMPARISON_METHODS,colors):
            recalls = []
            for seed in COMPARISON_SEEDS:
                curve = pd.read_csv(out/'模型'/f'{key}_s{seed}'/'test_threshold_curve.csv')
                values = [float(curve.loc[curve.normal_alerts_per_image<=v+1e-9,'recall'].max()) for v in x]
                recalls.append(values)
                froc_rows.extend({'method':key,'seed':seed,'normal_fp_per_image':float(a),'recall':float(b)}
                                 for a,b in zip(x,values))
            mean = np.mean(recalls,axis=0)*100
            deviation = np.std(recalls,axis=0,ddof=1)*100 if len(recalls)>1 else np.zeros_like(mean)
            ax.step(x,mean,where='post',color=color,label=name,linewidth=1.5 if key=='full' else 1.)
            ax.fill_between(x,np.maximum(0,mean-deviation),np.minimum(100,mean+deviation),
                            step='post',color=color,alpha=.08)
        ax.set(xlabel='False positives per normal image',ylabel='Bubble instance recall (%)',
               xlim=(0,2),ylim=(0,102))
        ax.legend(fontsize=7,loc='lower right',frameon=False,ncol=2)
        ax.grid(alpha=.18)
        fig.tight_layout(pad=.7)
        fig.savefig(out/'Fig13_Recall_false_alarm_curve.png',dpi=PAPER_DPI)
        fig.savefig(out/'Fig13_Recall_false_alarm_curve.pdf')
        plt.close(fig)
        _pf_csv(out/'Test_FROC_curves.csv', froc_rows)
        groups = pd.concat([pd.read_csv(out/'模型'/f'{key}_s{seed}'/'test_subgroups.csv')
                            for key,_ in COMPARISON_METHODS for seed in COMPARISON_SEEDS],ignore_index=True)
        _pf_csv(out/'Test_subgroup_metrics.csv', groups.to_dict('records'))
        fig,axes = plt.subplots(1,2,figsize=(10.5,3.5))
        for ax,dimension,categories in zip(axes,('interference','morphology'),
                                           (('low','medium','high'),PAPER_MORPHOLOGIES)):
            width = .09
            for j,((key,name),color) in enumerate(zip(COMPARISON_METHODS,colors)):
                data = groups[(groups.method==key)&(groups.dimension==dimension)]
                means = [data.loc[data.category==c,'recall'].mean()*100 for c in categories]
                errors = [data.loc[data.category==c,'recall'].std(ddof=1)*100 for c in categories]
                ax.bar(np.arange(len(categories))+(j-3.5)*width,means,width=width,
                       yerr=errors,capsize=1,color=color,label=name)
            labels = ([v.capitalize() for v in categories] if dimension=='interference'
                      else [PAPER_MORPHOLOGY_LABELS[v] for v in categories])
            totals = [int(groups[(groups.dimension==dimension)&(groups.category==c)].targets.iloc[0]) for c in categories]
            ax.set_xticks(np.arange(len(categories)),[f'{a}\n(n = {b})' for a,b in zip(labels,totals)])
            ax.set_ylabel('Instance recall (%)')
            ax.set_title('Common-motion interference' if dimension=='interference' else 'Bubble morphology',fontsize=10)
            ax.set_ylim(0,106)
            if dimension=='morphology':
                for position,count in enumerate(totals):
                    if count==0:
                        ax.text(position,48,'Not available',ha='center',va='center',
                                rotation=90,color='#667085',fontsize=8)
            ax.grid(axis='y',alpha=.15)
            ax.set_axisbelow(True)
        handles,labels = axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.005),ncol=4,frameon=False,fontsize=7)
        fig.tight_layout(rect=(0,.15,1,1),pad=.7)
        fig.savefig(out/'Fig14_Subgroup_recall.png',dpi=PAPER_DPI)
        fig.savefig(out/'Fig14_Subgroup_recall.pdf')
        plt.close(fig)
    return aggregated, english


def _comparison_report(out, records, summaries, protocol, english):
    counts = []
    for part in ('train','validation','test'):
        selected = [r for r in records if r['split']==part]
        counts.append(f"| {part} | {len(selected)} | {sum(r['kind']=='defect' for r in selected)} | "
                      f"{sum(r['kind']=='normal' for r in selected)} | {sum(len(r['instances']) for r in selected)} |")
    lines = ['# 预处理对比实验', '', '## 数据与训练协议', '',
        '| Split | Images | Defect images | Normal images | Bubble instances |',
        '|---|---:|---:|---:|---:|', *counts, '',
        f'八组各自训练YOLO11n，随机种子为{COMPARISON_SEEDS}，每次{ABLATION_YOLO_EPOCHS}轮。'
        '同一COCO初始化、510个同坐标训练裁块、AdamW、初始学习率0.001、batch 16。'
        '分析网格为原始4×4像素块中位数；384×384裁块对应原图1536×1536像素，重叠为原图512像素。', '',
        '逐图生成预处理输入，预处理只读取深度，法向图仅用于历史人工标注。PCA与RPCA逐列中心化，'
        '缺测在分解计算中以该列中位数填补，输出恢复原掩膜。RPCA采用PCP及inexact ALM，逐图收敛记录见RPCA_convergence.csv。', '',
        '每组独立用训练图确定固定编码量程，规则相同。原始/中值深度减训练集全局中位数，'
        '其余深度以0为中心，量程为训练采样绝对值的99.5百分位。CLAHE在逐行补偿的固定编码之后执行。'
        '编码参数见Encoding_ranges.json，测试图不重新拉伸。', '',
        '验证集正常图平均报警不超过1框/图，在满足约束的阈值中最大化召回，并按原消融规则处理并列。'
        '冻结后整图滑窗预测，原图坐标NMS IoU=0.45。工作点指标匹配IoU≥0.50。'
        'AP使用全测试集整图预测，按101点插值计算，AP50:95采用0.50至0.95步长0.05。'
        '仅命中排除标注且未命中目标的预测不计误报。', '',
        '## 测试结果', '', '结果为三个种子的均值±样本标准差。', '',
        '| Method | Precision (%) | Recall (%) | AP50 (%) | AP50-95 (%) | FP / normal image |',
        '|---|---:|---:|---:|---:|---:|']
    lines.extend('| '+' | '.join(row.values())+' |' for row in english)
    lines += ['', '## 结果读取', '',
        '- Table10_Preprocessing_comparison.csv为主要检测对比表。每种子的实测值及阈值见对比实验逐次结果.csv。',
        '- Fig12展示固定验证规则工作点的测试结果。不同方法测试正常图实际误报水平同时报告。',
        '- Fig13展示测试阈值扫描下的召回与正常图误报关系，阴影为随机种子的标准差。曲线用于描述，工作阈值始终来自验证集。',
        '- Fig14按图像干扰等级和气泡形态分组，n是测试目标数，正常图没有人为补充干扰标签。',
        '- Qualitative_examples为预先按测试样本列表选取的示例，绿色虚线为人工框，橙色实线为检测框。', '',
        '## 使用边界', '',
        '本实验为固定数据划分、固定16轮预算的三随机种子比较。未对每种基线执行独立的大范围参数搜索，'
        'PCA/RPCA为场景化实现，结果不能概括其全部变体。AP保留置信度≥0.001、每窗口最多100框的预测。'
        '各组编码参数从训练集独立估计，因此本轮完整方法与历史消融的绝对数值应分别引用。', '',
        f'代码SHA-256 {protocol["source_sha256"]}', '']
    lines += _comparison_result_analysis(out, records, summaries)
    (out/'实验报告.md').write_text('\n'.join(lines),encoding='utf-8')


def _comparison_result_analysis(out, records, summaries):
    import pandas as pd
    frame = pd.DataFrame(summaries)
    means = frame.groupby('method').mean(numeric_only=True)
    full, raw = means.loc['full'], means.loc['raw']
    lines = ['', '## 本轮结果分析', '',
        f'完整方法平均召回为{full.yolo_recall*100:.2f}%，原始深度为{raw.yolo_recall*100:.2f}%，'
        f'差值为{(full.yolo_recall-raw.yolo_recall)*100:+.2f}个百分点。'
        f'AP50分别为{full.ap50*100:.2f}%与{raw.ap50*100:.2f}%。'
        f'正常图平均报警分别为{full.yolo_normal_alerts_per_image:.2f}与{raw.yolo_normal_alerts_per_image:.2f}框/图。'
        '本轮数据不支持完整方法整体优于原始深度输入。', '',
        '原始深度的召回已接近上限，经过逐图补偿或增强后肉眼可见的局部差异改善，'
        '尚未稳定转化为本轮YOLO检测收益。预处理几何指标与最终检测指标需要分别解释。', '',
        'RPCA三种子波动很大。全部图像的分解均达到收敛阈值，数值收敛不能保证气泡进入稀疏分量。'
        '弱而平滑的气泡可能被低秩分量吸收，边缘变化可能留在稀疏分量；这些机制需要结合诊断曲线进一步核验，'
        '当前结果不足以把性能下降全部归因于分解模型或训练随机性。', '',
        '### 相同误报水平下的描述性比较', '',
        '下面结果由测试集完整阈值曲线得到，用于评价曲线，不用于反向选择本轮工作阈值。', '',
        '| Method | Recall at ≤0.10 FP/image (%) | Recall at ≤0.25 FP/image (%) | Recall at ≤0.50 FP/image (%) |',
        '|---|---:|---:|---:|']
    curve = pd.read_csv(out/'Test_FROC_curves.csv')
    fixed_rows = []
    for method,name in COMPARISON_METHODS:
        values = []
        for budget in (.10,.25,.50):
            selected = curve[(curve.method==method)&np.isclose(curve.normal_fp_per_image,budget)].recall
            values.append(f'{selected.mean()*100:.2f} ± {selected.std(ddof=1)*100:.2f}')
            fixed_rows.append({'method':method,'fp_budget':budget,'mean_recall':float(selected.mean()),
                               'std_recall':float(selected.std(ddof=1))})
        lines.append('| '+' | '.join([name,*values])+' |')
    _pf_csv(out/'Matched_false_alarm_recall.csv',fixed_rows)
    test = [r for r in records if r['split']=='test']
    targets = {category:sum(json.loads(i['morphologies'])==[category] for r in test for i in r['instances'])
               for category in PAPER_MORPHOLOGIES}
    missing = [PAPER_MORPHOLOGY_LABELS[category] for category,count in targets.items() if count==0]
    lines += ['', '### 测试集覆盖与后续实验', '',
        '测试形态实例数为 '+', '.join(f'{PAPER_MORPHOLOGY_LABELS[k]} {v}' for k,v in targets.items())+'。']
    if missing:
        lines.append('缺少测试实例的形态为 '+', '.join(missing)+'，该形态的召回不能计算，图14明确标记缺少样本。')
    groups = pd.read_csv(out/'Test_subgroup_metrics.csv')
    for dimension,category,label in [('interference','high','大干扰'),('morphology','broad_shallow','低隆起')]:
        subset = groups[(groups.dimension==dimension)&(groups.category==category)]
        a = subset.loc[subset.method=='full','recall'].mean()
        b = subset.loc[subset.method=='raw','recall'].mean()
        lines.append(f'{label}组完整方法平均召回为{a*100:.2f}%，原始深度为{b*100:.2f}%，'
                     '本轮该组同样未体现预期增益。')
    lines += ['',
        '优先排查完整方法的漏检实例及增强区域、训练与验证图中的边缘误报，并分辨补偿、编码和增强的各自影响。'
        '可在训练/验证集新增补偿残差输入、原始与补偿双支输入的诊断，观察静态结构移除是否损失检测上下文。'
        '后续训练预算应依据训练/验证收敛曲线统一确定，参数只能在训练/验证集选择。', '',
        '本轮测试结果已经用于发现问题；进一步优化后的确认应使用新增独立测试数据或预先固定的交叉验证，'
        '同时保留本轮结果。新增测试集需要覆盖不规则形态，原冻结划分不因本轮结果而重排。', '']
    return lines


def _comparison_examples(records, scratch, out, coding):
    """按预先固定的文件排序选测试样本，不用检出或增强成绩挑选。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    test = sorted([r for r in records if r['split']=='test'], key=lambda r:Path(r['depth_path']).name)
    selected = []
    for morphology in PAPER_MORPHOLOGIES:
        options = [(r,i) for r in test for i in r['instances']
                   if json.loads(i['morphologies'])==[morphology]]
        if options:
            selected.append((morphology, *options[0]))
    normal = [r for r in test if r['kind']=='normal']
    if normal:
        selected.append(('normal_edge',normal[0],None))
    folder = out/'Qualitative_examples'
    folder.mkdir(exist_ok=True)
    sources = []
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8}):
        for category,record,instance in selected:
            index = next(i for i,r in enumerate(records) if r['sample_id']==record['sample_id'])
            raw = _comparison_image(scratch,'raw',index)
            if instance:
                x0,y0,x1,y1 = _pd_box(json.loads(instance['bbox_xyxy']),raw.shape)
                pad_x,pad_y = max(35,x1-x0),max(35,y1-y0)
                left,right = max(0,x0-pad_x),min(raw.shape[1],x1+pad_x)
                top,bottom = max(0,y0-pad_y),min(raw.shape[0],y1+pad_y)
            else:
                valid = np.isfinite(raw)
                columns = np.flatnonzero(valid.mean(axis=0)>.5)
                left,right = max(0,int(columns[-1])-90),min(raw.shape[1],int(columns[-1])+15)
                top,bottom = max(0,raw.shape[0]//2-90),min(raw.shape[0],raw.shape[0]//2+90)
            fig,axes = plt.subplots(2,4,figsize=(10.4,5.3))
            for ax,(method,name) in zip(axes.flat,COMPARISON_METHODS):
                image = _comparison_image(scratch,method,index)
                encoded = _comparison_encoding(image,method,coding[method])
                ax.imshow(encoded[top:bottom,left:right],cmap='gray',vmin=0,vmax=255,
                          extent=(left*STRIDE,right*STRIDE,bottom*STRIDE,top*STRIDE),aspect='auto')
                for target in record['instances']:
                    a,b,c,d = json.loads(target['bbox_xyxy'])
                    ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,ec='#35D07F',lw=1.,ls='--'))
                model_dir = out/'模型'/f'{method}_s{COMPARISON_SEEDS[0]}'
                metrics = json.loads((model_dir/'实测指标.json').read_text(encoding='utf-8'))
                saved = json.loads((model_dir/'yolo_test_predictions.json').read_text(encoding='utf-8'))
                boxes = next(r['boxes_xyxy_confidence'] for r in saved if r['sample_id']==record['sample_id'])
                for a,b,c,d,score in boxes:
                    if score>=metrics['yolo_threshold']:
                        ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,ec='#FFB547',lw=.9))
                ax.set_xlim(left*STRIDE,right*STRIDE)
                ax.set_ylim(bottom*STRIDE,top*STRIDE)
                ax.set_title(name,fontsize=9)
                ax.set_xlabel('Tire-width column (pixel)')
                ax.set_ylabel('Scan row (pixel)')
                ax.tick_params(labelsize=6)
            fig.tight_layout(pad=.6)
            fig.savefig(folder/f'{category}.png',dpi=PAPER_DPI)
            fig.savefig(folder/f'{category}.pdf')
            plt.close(fig)
            sources.append({'category':category,'filename':Path(record['depth_path']).name,
                            'sample_id':record['sample_id'], 'instance_id':instance['instance_id'] if instance else '',
                            'seed':COMPARISON_SEEDS[0], 'selection':'first sorted test example per morphology; first normal'})
    _pf_csv(folder/'Example_sources.csv',sources)


def paper_comparison_run():
    import os
    import shutil
    import torch
    import ultralytics
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from threadpoolctl import threadpool_limits
    from collections import Counter
    if not torch.cuda.is_available():
        raise RuntimeError('正式八组YOLO对比需要CUDA。')
    if COMPARISON_MEDIAN_SIZE<1 or COMPARISON_MEDIAN_SIZE%2!=1:
        raise ValueError('中值窗口应为正奇数。')
    records = _ablation_records()
    resume = COMPARISON_RESUME_DIR
    if '--comparison-resume' in sys.argv:
        resume = sys.argv[sys.argv.index('--comparison-resume')+1]
    out = (Path(resume) if resume else
           PAPER_OUTPUT.parent/'预处理对比与YOLO'/datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=True)
    base = Path(tempfile.gettempdir())/'tire_paper_comparison'
    base.mkdir(exist_ok=True)
    (base/'Ultralytics').mkdir(exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(base)
    os.environ['WANDB_MODE'] = 'disabled'
    weights = Path(tempfile.gettempdir())/'tire_paper_ablation'/ABLATION_YOLO_WEIGHTS
    if not weights.is_file():
        weights = base/ABLATION_YOLO_WEIGHTS
        from ultralytics.utils.downloads import attempt_download_asset
        attempt_download_asset(str(weights))
    parameters = {'seeds':list(COMPARISON_SEEDS),'epochs':ABLATION_YOLO_EPOCHS,
        'methods':[key for key,_ in COMPARISON_METHODS], 'median_size':COMPARISON_MEDIAN_SIZE,
        'pca_rank':COMPARISON_PCA_RANK, 'rpca_lambda_scale':COMPARISON_RPCA_LAMBDA_SCALE,
        'rpca_tolerance':COMPARISON_RPCA_TOLERANCE,'rpca_max_iterations':COMPARISON_RPCA_MAX_ITERATIONS,
        'clahe_clip':COMPARISON_CLAHE_CLIP,'clahe_grid':list(COMPARISON_CLAHE_GRID),
        'unsharp_sigma':COMPARISON_UNSHARP_SIGMA,'unsharp_gain':COMPARISON_UNSHARP_GAIN,
        'depth_quantile':COMPARISON_DEPTH_QUANTILE,'prediction_floor':COMPARISON_PREDICTION_FLOOR,
        'core_fingerprint':CORE_FINGERPRINT,'tile':ABLATION_YOLO_TILE,'overlap':ABLATION_TILE_OVERLAP,
        'batch':ABLATION_YOLO_BATCH,'stride':STRIDE,'device':ABLATION_YOLO_DEVICE,
        'validation_normal_budget':NORMAL_ALERT_BUDGET_BALANCED,
        'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
        'records_sha256':hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()}
    parameters_hash = hashlib.sha256(json.dumps(parameters,sort_keys=True).encode()).hexdigest()
    previous = out/'实验协议.json'
    if previous.exists():
        protocol = json.loads(previous.read_text(encoding='utf-8'))
        if protocol['parameters_sha256']!=parameters_hash:
            raise ValueError('续跑参数、原图内容、标签或划分与本次协议不同。')
        scratch = Path(protocol['temporary_workspace'])
        scratch.mkdir(parents=True,exist_ok=True)
    else:
        scratch = Path(tempfile.mkdtemp(prefix='run_',dir=base))
        protocol = {'parameters':parameters,'parameters_sha256':parameters_hash,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'created_at':datetime.now().isoformat(),'temporary_workspace':str(scratch),
            'images':dict(Counter(r['split'] for r in records)),
            'instances':{s:sum(len(r['instances']) for r in records if r['split']==s)
                         for s in ('train','validation','test')},
            'torch':torch.__version__,'ultralytics':ultralytics.__version__,
            'gpu':torch.cuda.get_device_name(0),'original_data_modified':False}
        json_write(previous,protocol)
        json_write(out/'固定数据划分.json',records)
    print(f'正式对比目录：{out}\n临时目录：{scratch}',flush=True)
    for key in ('full','raw','median','row_median','pca','rpca','unsharp'):
        (scratch/key).mkdir(exist_ok=True)
    prepared = [None]*len(records)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=COMPARISON_PREP_WORKERS) as pool:
        futures = {}
        for i,record in enumerate(records):
            checkpoint = scratch/f'prepared_{i:03d}.json'
            if checkpoint.is_file():
                prepared[i] = json.loads(checkpoint.read_text(encoding='utf-8'))
            else:
                futures[pool.submit(_comparison_prepare,record,i,scratch)] = i
        completed = sum(r is not None for r in prepared)
        for future in as_completed(futures):
            i = futures[future]
            prepared[i] = future.result()
            json_write(scratch/f'prepared_{i:03d}.json',prepared[i])
            completed += 1
            if completed%10==0 or completed==len(records):
                print(f'八组预处理 {completed}/{len(records)}，RPCA最后相对残差 '
                      f'{prepared[i]["rpca"]["relative_residual"]:.2e}',flush=True)
    convergence = [{'sample_id':r['sample_id'],'split':r['split'],**p['rpca']} for r,p in zip(records,prepared)]
    _pf_csv(out/'RPCA_convergence.csv',convergence)
    if not all(row['converged'] for row in convergence):
        raise RuntimeError('部分RPCA未收敛，请检查正式收敛记录后调整求解器。')
    samples = []
    for i,record in enumerate(records):
        if record['split']=='train':
            with np.load(scratch/'full'/f'{i:03d}.npz') as archive:
                values = np.abs(archive['residual'][::8,::8])
                samples.append(values[np.isfinite(values)])
    reference_limit = max(ENHANCEMENT_MAX_INCREMENT,
                          float(np.quantile(np.concatenate(samples),COMPARISON_DEPTH_QUANTILE)))
    # 完整方法只训练一次前级评分器，此后各YOLO随机种子共用相同预处理输入。
    candidate_records = [{'full':p['full']} for p in prepared]
    _,preprocessing = _ablation_apply_variant(records,candidate_records,scratch,out,'full',reference_limit)
    json_write(out/'完整方法预处理指标.json',preprocessing)
    model_bundle = joblib.load(out/'模型'/'full'/'candidate.joblib')
    merged = [{**record,**p['full']} for record,p in zip(records,prepared)]
    score_lists = score_rows(merged,model_bundle['model'])
    for i,(record,scores) in enumerate(zip(merged,score_lists)):
        with np.load(scratch/'full'/f'{i:03d}.npz') as archive:
            feat = {key:archive[key] for key in ('residual','score','amplitude','distance')}
        _,increment = enhancement_maps(feat,record['predictions'],scores,model_bundle['threshold'])
        np.savez(scratch/'full'/f'{i:03d}.npz',**feat,image=feat['residual']+increment)
    coding = {method:_comparison_coding(records,scratch,method) for method,_ in COMPARISON_METHODS}
    json_write(out/'Encoding_ranges.json',coding)
    summaries = []
    for method,name in COMPARISON_METHODS:
        print(f'导出固定坐标裁块：{name}',flush=True)
        root,count = _comparison_export(records,scratch,method,coding[method])
        if count!=510:
            raise ValueError(f'训练裁块数偏离历史冻结实验：{method}={count}')
        for seed in COMPARISON_SEEDS:
            key = f'{method}_s{seed}'
            model_dir = out/'模型'/key
            model_dir.mkdir(parents=True,exist_ok=True)
            saved = model_dir/'实测指标.json'
            if saved.exists():
                summary = json.loads(saved.read_text(encoding='utf-8'))
                print(f'沿用已完成 {key}',flush=True)
            else:
                print(f'开始训练 {key}，{ABLATION_YOLO_EPOCHS}轮',flush=True)
                metrics = _ablation_train_detect(root,scratch,out,key,records,weights,
                                                seed=seed,prediction_floor=COMPARISON_PREDICTION_FLOOR)
                summary = _comparison_evaluate(records,out,method,seed,{**metrics,'train_tiles':count})
                print(f'完成 {key}：Recall={summary["yolo_recall"]:.4f}，AP50={summary["ap50"]:.4f}，'
                      f'FP/normal={summary["yolo_normal_alerts_per_image"]:.4f}',flush=True)
            summaries.append(summary)
            _pf_csv(out/'对比实验逐次结果.csv',summaries)
            json_write(out/'已完成组实测指标.json',summaries)
    _,english = _comparison_figures(out,summaries)
    _comparison_examples(records,scratch,out,coding)
    _comparison_report(out,records,summaries,protocol,english)
    json_write(out/'完成核验.json',{'completed_at':datetime.now().isoformat(),
        'methods':len(COMPARISON_METHODS),'runs':len(summaries),'seeds':list(COMPARISON_SEEDS),
        'train_tiles_per_run':510,'test_targets':43,'rpca_all_converged':True,
        'parameters_sha256':parameters_hash,'raw_data_unchanged':True})
    resolved = scratch.resolve(strict=True)
    if resolved.parent!=base.resolve() or not resolved.name.startswith('run_'):
        raise ValueError(f'临时目录范围校验失败：{resolved}')
    shutil.rmtree(resolved)
    print(f'八组、三个种子全部完成：{out}',flush=True)
    return out


def _expanded_fill(image):
    valid = np.isfinite(image)
    if not valid.any():
        raise ValueError('预处理输入没有有效深度。')
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return image[tuple(nearest)].astype('float32')


def _expanded_filter(z, method, parameters):
    """经典算子按深度场执行，最终逐点恢复原缺测掩膜。"""
    import cv2
    from scipy.signal import savgol_filter
    valid = np.isfinite(z)
    filled = _expanded_fill(z)
    difference = (z[:,1:]-z[:,:-1])
    difference = difference[np.isfinite(difference)]
    noise = max(.25, float(1.4826*np.median(np.abs(difference-np.median(difference)))/np.sqrt(2)))
    if method=='gaussian':
        weights = gaussian_filter(valid.astype('float32'),parameters['sigma'])
        result = gaussian_filter(np.nan_to_num(z),parameters['sigma'])/np.maximum(weights,1e-6)
    elif method=='bilateral':
        result = cv2.bilateralFilter(filled,parameters['diameter'],
            parameters['sigma_color_noise']*noise,parameters['sigma_space'])
    elif method=='guided':
        width = 2*parameters['radius']+1
        mean = uniform_filter(filled,size=width,mode='reflect')
        variance = np.maximum(uniform_filter(filled**2,size=width,mode='reflect')-mean**2,0.)
        coefficient = variance/(variance+parameters['epsilon_noise_squared']*noise**2)
        intercept = (1-coefficient)*mean
        result = uniform_filter(coefficient,size=width,mode='reflect')*filled+uniform_filter(intercept,size=width,mode='reflect')
    elif method=='nlm':
        lo,hi = float(filled.min()),float(filled.max())
        span = max(hi-lo,1e-6)
        gray = np.round(np.clip((filled-lo)/span*255,0,255)).astype('uint8')
        result = cv2.fastNlMeansDenoising(gray,None,parameters['h'],
            parameters['template_window'],parameters['search_window']).astype('float32')/255*span+lo
    elif method=='wavelet':
        import pywt
        coefficients = pywt.wavedec2(filled,parameters['wavelet'],level=parameters['level'],mode='symmetric')
        diagonal = coefficients[-1][2]
        sigma = max(1e-6,float(np.median(np.abs(diagonal-np.median(diagonal)))/.67448975))
        threshold = parameters['threshold_multiplier']*sigma*np.sqrt(2*np.log(valid.sum()))
        shrunk = [coefficients[0],*[tuple(pywt.threshold(v,threshold,mode='soft') for v in group)
                                   for group in coefficients[1:]]]
        result = pywt.waverec2(shrunk,parameters['wavelet'],mode='symmetric')[:z.shape[0],:z.shape[1]]
    elif method in ('savgol','polynomial','tophat'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            centered = z-np.nanmedian(z,axis=0)
            common = np.nanmedian(centered,axis=1)
        observed = np.isfinite(common)
        common = np.interp(np.arange(len(common)),np.flatnonzero(observed),common[observed])
        if method=='savgol':
            common = savgol_filter(common,parameters['window'],parameters['order'],mode='interp')
        elif method=='polynomial':
            positions = np.linspace(-1,1,len(common))
            coefficients = np.polynomial.polynomial.polyfit(positions,common,parameters['degree'])
            common = np.polynomial.polynomial.polyval(positions,coefficients)
        if method=='tophat':
            # 标准白顶帽 = 逐列中心化深度 - 矩形结构元形态学开运算。
            filled_centered = _expanded_fill(centered)
            width = parameters['diameter']
            background = cv2.morphologyEx(filled_centered,cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT,(width,width)),borderType=cv2.BORDER_REFLECT)
            result = filled_centered-background
        else:
            result = centered-common[:,None]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                result -= np.nanmedian(result,axis=0)
    else:
        raise ValueError('未知主流对比方法：'+method)
    return np.where(valid,result,np.nan).astype('float32')


def _expanded_prepare(record,index,scratch):
    z,_ = read(record['depth_path'])
    for method,settings in EXPANDED_COMPARISON_PARAMETERS.items():
        for setting,parameters in enumerate(settings):
            path = scratch/f'{method}_p{setting}'/f'{index:03d}.npz'
            if path.exists():
                continue
            image = _expanded_filter(z,method,parameters)
            if not np.array_equal(np.isfinite(image),np.isfinite(z)):
                raise ValueError('预处理改变有效观测掩膜：'+method)
            np.savez(path,image=image)
    return index


def _expanded_coding(records,scratch,key,method):
    values = []
    for index,record in enumerate(records):
        if record['split']=='train':
            image = _comparison_image(scratch,key,index)[::8,::8]
            values.append(image[np.isfinite(image)])
    values = np.concatenate(values)
    center = 0. if method in ('savgol','polynomial','tophat') else float(np.median(values))
    limit = max(ENHANCEMENT_MAX_INCREMENT,float(np.quantile(np.abs(values-center),COMPARISON_DEPTH_QUANTILE)))
    return {'center':center,'limit':limit,'training_quantile':COMPARISON_DEPTH_QUANTILE,
            'training_values':len(values),'clahe_after_encoding':False}


def _expanded_test_checkpoint(records,root,out,key,weights,validation_metrics):
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights))
    indices = [i for i,r in enumerate(records) if r['split']=='test']
    test = [records[i] for i in indices]
    predictions = _ablation_yolo_predict(model,root,'test',records,indices,confidence=COMPARISON_PREDICTION_FLOOR)
    folder = out/'模型'/key
    json_write(folder/'yolo_test_predictions.json',[
        {'sample_id':r['sample_id'],'boxes_xyxy_confidence':p.tolist()} for r,p in zip(test,predictions)])
    metrics = _ablation_detector_metrics(test,predictions,validation_metrics['yolo_threshold'])
    _pf_csv(folder/'yolo_test_by_image.csv',[
        {'sample_id':r['sample_id'],'kind':r['kind'],**_ablation_image_detail(r,p,validation_metrics['yolo_threshold'])}
        for r,p in zip(test,predictions)])
    del model
    torch.cuda.empty_cache()
    return {**{'yolo_'+k:v for k,v in metrics.items()},**validation_metrics,'train_tiles':510}


def _expanded_group_table(out,summaries):
    import pandas as pd
    rows = []
    for summary in summaries:
        method,seed = summary['method'],summary['seed']
        folder = out/'模型'/f'{method}_s{seed}'
        source = folder if folder.exists() else EXPANDED_COMPARISON_SOURCE/'模型'/f'{method}_s{seed}'
        table = pd.read_csv(source/'test_subgroups.csv')
        rows.extend(table.to_dict('records'))
    _pf_csv(out/'全部方法_测试集分组结果.csv',rows)
    return pd.DataFrame(rows)


def _expanded_outputs(out,records,summaries,selections,trial_rows):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = {**dict(COMPARISON_METHODS),**EXPANDED_METHOD_LABELS}
    methods = [key for key,_ in COMPARISON_METHODS if key!='full']+list(EXPANDED_COMPARISON_PARAMETERS)+['full']
    frame = pd.DataFrame(summaries)
    metrics = ('yolo_precision','yolo_recall','ap50','ap50_95','yolo_normal_alerts_per_image')
    columns = ('Precision (%)','Recall (%)','AP50 (%)','AP50-95 (%)','FP / normal image')
    table = []
    stats = []
    validation = [r for r in records if r['split']=='validation']
    for method in methods:
        subset = frame[frame.method==method]
        if len(subset)!=len(COMPARISON_SEEDS):
            raise ValueError(f'{method}没有完成三个种子。')
        row = {'Method':names[method]}
        stat = {'method':method}
        validation_ap = []
        for seed in COMPARISON_SEEDS:
            folder = out/'模型'/f'{method}_s{seed}'
            folder = folder if folder.exists() else EXPANDED_COMPARISON_SOURCE/'模型'/f'{method}_s{seed}'
            saved = json.loads((folder/'yolo_validation_predictions.json').read_text(encoding='utf-8'))
            by_id = {r['sample_id']:np.array(r['boxes_xyxy_confidence']).reshape(-1,5) for r in saved}
            validation_ap.append(_comparison_average_precision(validation,[by_id[r['sample_id']] for r in validation],.5))
        stat['validation_ap50_mean'] = float(np.mean(validation_ap))
        for metric,column in zip(metrics,columns):
            factor = 1 if metric==metrics[-1] else 100
            mean,deviation = float(subset[metric].mean()),float(subset[metric].std(ddof=1))
            row[column] = f'{mean*factor:.2f} ± {deviation*factor:.2f}'
            stat[metric+'_mean'],stat[metric+'_std'] = mean,deviation
        table.append(row)
        stats.append(stat)
    _pf_csv(out/'Table_全部16种方法.csv',table)
    _pf_csv(out/'全部方法_汇总数值.csv',stats)
    _pf_csv(out/'全部方法_逐次结果.csv',summaries)
    _pf_csv(out/'验证集参数选择记录.csv',trial_rows)
    # 每技术类别选择平均验证AP50最高者，原始输入和本文方法强制保留。
    families = {
        'Denoising':('median','gaussian','bilateral','guided','nlm','wavelet'),
        'Motion estimation':('row_median','pca','savgol','polynomial'),
        'Background separation':('rpca','tophat'),
        'Conventional enhancement':('clahe','unsharp'),
    }
    by_method = {r['method']:r for r in stats}
    representatives = {family:max(options,key=lambda k:by_method[k]['validation_ap50_mean'])
                       for family,options in families.items()}
    primary = ['raw',*representatives.values(),'full']
    _pf_csv(out/'Table_代表性方法主表.csv',[table[methods.index(key)] for key in primary])
    json_write(out/'主表选取依据.json',{'criterion':'highest mean validation AP50 within each predeclared technical family',
        'families':{k:list(v) for k,v in families.items()},'representatives':representatives,
        'forced_methods':['raw','full'],'test_metrics_used_for_selection':False,
        'parameters_selected':selections})
    groups = _expanded_group_table(out,summaries)
    group_summary = []
    for method in methods:
        for dimension,categories in (('interference',('low','medium','high')),('morphology',PAPER_MORPHOLOGIES)):
            for category in categories:
                selected = groups[(groups.method==method)&(groups.dimension==dimension)&(groups.category==category)]
                group_summary.append({'method':method,'dimension':dimension,'category':category,
                    'targets':int(selected.targets.iloc[0]),'recall_mean':float(selected.recall.mean()) if selected.targets.iloc[0] else None,
                    'recall_std':float(selected.recall.std(ddof=1)) if selected.targets.iloc[0] else None})
    _pf_csv(out/'全部方法_分组汇总.csv',group_summary)
    comparisons = []
    full_seeds = frame[frame.method=='full'].set_index('seed')
    for method in methods:
        if method=='full':
            continue
        baseline = frame[frame.method==method].set_index('seed')
        for metric in metrics:
            difference = full_seeds[metric]-baseline[metric]
            comparisons.append({'method':method,'metric':metric,'proposed_minus_baseline_mean':float(difference.mean()),
                                'paired_seed_difference_std':float(difference.std(ddof=1))})
    _pf_csv(out/'本文相对各方法_配对差值.csv',comparisons)
    colors = ['#6C7888','#4C78A8','#72B7B2','#E6A23C','#8064A2','#CB4B56']
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.facecolor':'white'}):
        fig,axes = plt.subplots(1,3,figsize=(10.5,3.4))
        for ax,metric,title in zip(axes,('yolo_recall','ap50','yolo_normal_alerts_per_image'),
                                  ('Instance recall','AP at IoU = 0.50','Normal-image false alarms')):
            factor = 1 if metric==metrics[-1] else 100
            means = np.array([by_method[key][metric+'_mean']*factor for key in primary])
            deviations = np.array([by_method[key][metric+'_std']*factor for key in primary])
            errors = np.stack([np.minimum(deviations,means),np.minimum(deviations,100-means) if factor==100 else deviations])
            ax.bar(np.arange(len(primary)),means,yerr=errors,color=colors,capsize=2,width=.68)
            short_labels = {'raw':'Raw','median':'Median','gaussian':'Gaussian','bilateral':'Bilateral',
                'guided':'Guided','nlm':'NLM','wavelet':'Wavelet','row_median':'Row median','pca':'PCA',
                'savgol':'SG trend','polynomial':'Polynomial','rpca':'RPCA','tophat':'White top-hat',
                'clahe':'CLAHE','unsharp':'Unsharp','full':'Proposed'}
            ax.set_xticks(np.arange(len(primary)),[short_labels[key] for key in primary],rotation=30,ha='right')
            ax.set_ylabel('Percentage (%)' if factor==100 else 'False positives / normal image')
            ax.set_title(title,fontsize=10)
            ax.grid(axis='y',alpha=.18)
            ax.set_axisbelow(True)
        fig.tight_layout(pad=.7)
        fig.savefig(out/'Fig_Representative_methods.png',dpi=PAPER_DPI)
        fig.savefig(out/'Fig_Representative_methods.pdf')
        plt.close(fig)
        fig,axes = plt.subplots(1,3,figsize=(10.3,6.2),sharey=True)
        positions = np.arange(len(methods))
        for ax,metric,title in zip(axes,('yolo_recall','ap50','yolo_normal_alerts_per_image'),
                                  ('Recall (%)','AP50 (%)','FP / normal image')):
            factor = 1 if metric==metrics[-1] else 100
            means = np.array([by_method[key][metric+'_mean']*factor for key in methods])
            deviations = np.array([by_method[key][metric+'_std']*factor for key in methods])
            ax.barh(positions,means,color=['#CB4B56' if key=='full' else '#4C78A8' for key in methods],height=.65)
            ax.errorbar(means,positions,xerr=np.stack([np.minimum(deviations,means),
                np.minimum(deviations,100-means) if factor==100 else deviations]),fmt='none',ecolor='#354052',capsize=2,lw=.7)
            ax.set_title(title,fontsize=10)
            ax.grid(axis='x',alpha=.16)
            ax.set_axisbelow(True)
        axes[0].set_yticks(positions,[names[key] for key in methods])
        axes[0].invert_yaxis()
        fig.tight_layout(pad=.6)
        fig.savefig(out/'Fig_All_methods.png',dpi=PAPER_DPI)
        fig.savefig(out/'Fig_All_methods.pdf')
        plt.close(fig)
        fig,ax = plt.subplots(figsize=(8.,5.2))
        recall_matrix = []
        for method in methods:
            recall_matrix.append([next(r['recall_mean'] for r in group_summary
                                 if r['method']==method and r['dimension']=='interference' and r['category']==level)*100
                                 for level in ('low','medium','high')])
        heatmap = ax.imshow(recall_matrix,cmap='YlGnBu',vmin=0,vmax=100,aspect='auto')
        for i,row in enumerate(recall_matrix):
            for j,value in enumerate(row):
                ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=7,
                        color='white' if value>65 else '#263238')
        ax.set_xticks([0,1,2],['Low (18 instances)','Moderate (15 instances)','High (10 instances)'])
        ax.set_yticks(positions,[names[key] for key in methods])
        ax.set_title('Test recall by common-motion interference (%)',fontsize=10)
        fig.colorbar(heatmap,ax=ax,pad=.025,fraction=.035)
        fig.tight_layout(pad=.6)
        fig.savefig(out/'Fig_Interference_recall.png',dpi=PAPER_DPI)
        fig.savefig(out/'Fig_Interference_recall.pdf')
        plt.close(fig)
    lines = ['# 扩展主流预处理对比实验', '',
        '在前轮8种方法基础上新增8种经典方法。每类提供两档参数，各训练一个固定种子的YOLO11n，'
        '仅根据整图验证集AP50选择参数，再补齐三个种子的最终测试。未选参数不运行测试推理。', '',
        '沿用271张原图的冻结划分，训练/验证/测试为163/55/53张，目标实例128/43/43。'
        'YOLO11n均从同一COCO权重初始化，510个同坐标训练裁块，16轮AdamW训练，'
        '种子20261116、20261117、20261118。所有输入来自原始深度。', '',
        '本轮为已有测试集上的探索性扩展。前轮结果已被分析，当前测试不能充当全新独立确认。'
        '旧方法结果保留并引用原正式输出，新方法权重与预测保存在本目录。', '',
        '## 主表的选取规则', '',
        '原始输入与完整方法强制保留，其余四个技术类别各保留平均验证AP50最高的方法。'
        '所有16种方法的测试结果见Table_全部16种方法.csv，主表不是按测试优劣筛选。', '',
        '主图中的SG表示Savitzky-Golay趋势估计，Unsharp表示逐行中位数补偿后的反锐化增强。', '',
        '| Method | Precision (%) | Recall (%) | AP50 (%) | AP50-95 (%) | FP / normal image |',
        '|---|---:|---:|---:|---:|---:|']
    lines += ['| '+' | '.join(table[methods.index(key)].values())+' |' for key in primary]
    full = by_method['full']
    lines += ['', '## 结果解读', '',
        f"本文方法平均召回为{full['yolo_recall_mean']*100:.2f}%，AP50为{full['ap50_mean']*100:.2f}%，"
        f"正常图平均报警{full['yolo_normal_alerts_per_image_mean']:.2f}框/图。"]
    better_ap = [names[key] for key in methods if key!='full' and full['ap50_mean']>by_method[key]['ap50_mean']]
    worse_ap = [names[key] for key in methods if key!='full' and full['ap50_mean']<=by_method[key]['ap50_mean']]
    lines += ['本文方法的平均AP50高于 '+', '.join(better_ap)+'。',
              '平均AP50未超过 '+', '.join(worse_ap)+'。', '',
              '这些比较描述固定训练预算下的观察差异，不能凭三次种子平均值宣称统计显著。'
              '评价需要同时查看召回、AP及误报，完整方法不能仅通过移除强基线获得优势结论。', '',
              '测试集没有不规则型实例，该形态不报告测试召回。大干扰仅10个目标，单次一个目标对应10个百分点。', '',
              '## 方法实现与参数', '']
    for method,settings in EXPANDED_COMPARISON_PARAMETERS.items():
        lines.append(f'- {EXPANDED_METHOD_LABELS[method]}，验证选取参数 {selections[method]["parameters"]}。')
    lines += ['',
        '双边滤波与引导滤波的强度参数按逐图有效相邻列差分的稳健噪声估计定标。'
        '非局部均值以逐图全范围线性转8位执行，再映回原深度单位，量化是该OpenCV实现的一部分。'
        '小波采用db2软阈值，阈值由最高频对角子带MAD估计。', '',
        'SG和多项式使用逐列中心化后的行中位轨迹估计共同趋势，再扣除趋势并估计固定列基形。'
        '顶帽是逐列中心化深度减去矩形结构元开运算背景。所有算法输出恢复原有效掩膜。'
        '8位编码范围仅从训练集估计，缺测编码0，有效编码1至254。', '',
        '## 原始理论来源', '',
        '- Bilateral filtering, Tomasi and Manduchi (1998), https://doi.org/10.1109/ICCV.1998.710815',
        '- Guided image filtering, He et al. (2013), https://doi.org/10.1109/TPAMI.2012.213',
        '- Non-local means, Buades et al. (2005), https://doi.org/10.1109/CVPR.2005.38',
        '- Wavelet shrinkage, Donoho (1995), https://doi.org/10.1109/18.382009',
        '- Savitzky-Golay filtering, Savitzky and Golay (1964), https://doi.org/10.1021/ac60214a047',
        '- Robust PCA / PCP, Candes et al. (2011), https://doi.org/10.1145/1970392.1970395', '',
        '基线属于经典主流预处理，本文未把它们描述为最新专用轮胎检测网络。']
    (out/'扩展对比实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    return primary


def paper_expanded_comparison_run():
    import os
    import shutil
    import torch
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from threadpoolctl import threadpool_limits
    records = _ablation_records()
    source = EXPANDED_COMPARISON_SOURCE
    source_protocol = json.loads((source/'实验协议.json').read_text(encoding='utf-8'))
    current_hash = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    if source_protocol['parameters']['records_sha256']!=current_hash:
        raise ValueError('扩展比较的数据或标签已偏离前轮冻结记录。')
    if source_protocol['parameters']['core_fingerprint']!=CORE_FINGERPRINT:
        raise ValueError('完整方法核心算法已变，不能直接复用前轮结果。')
    resume = None
    if '--expanded-resume' in sys.argv:
        resume = sys.argv[sys.argv.index('--expanded-resume')+1]
    out = Path(resume) if resume else PAPER_OUTPUT.parent/'主流预处理扩展对比'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=True)
    base = Path(tempfile.gettempdir())/'tire_expanded_comparison'
    base.mkdir(exist_ok=True)
    (base/'Ultralytics').mkdir(exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(base)
    os.environ['WANDB_MODE'] = 'disabled'
    weights = Path(tempfile.gettempdir())/'tire_paper_ablation'/ABLATION_YOLO_WEIGHTS
    parameters = {'source':str(source),'settings':EXPANDED_COMPARISON_PARAMETERS,
        'seeds':list(COMPARISON_SEEDS),'epochs':ABLATION_YOLO_EPOCHS,'records_sha256':current_hash,
        'core_fingerprint':CORE_FINGERPRINT,'selection':'validation AP50 from first fixed seed',
        'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
        'tile':ABLATION_YOLO_TILE,'overlap':ABLATION_TILE_OVERLAP,'batch':ABLATION_YOLO_BATCH,
        'depth_quantile':COMPARISON_DEPTH_QUANTILE,'prediction_floor':COMPARISON_PREDICTION_FLOOR,
        'representative_selection':'best mean validation AP50 within four predeclared method families'}
    fingerprint = hashlib.sha256(json.dumps(parameters,sort_keys=True).encode()).hexdigest()
    protocol_path = out/'实验协议.json'
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        if protocol['parameters_sha256']!=fingerprint:
            raise ValueError('扩展实验续跑参数不同。')
        scratch = Path(protocol['temporary_workspace'])
        if not scratch.exists():
            raise ValueError('本轮临时输入已清理，请创建新实验。')
    else:
        scratch = Path(tempfile.mkdtemp(prefix='run_',dir=base))
        protocol = {'parameters':parameters,'parameters_sha256':fingerprint,
            'created_at':datetime.now().isoformat(),'temporary_workspace':str(scratch),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'old_results_reused':True,'testing_purpose':'exploratory extension after prior test inspection'}
        json_write(protocol_path,protocol)
        json_write(out/'固定数据划分.json',records)
    if not torch.cuda.is_available():
        raise RuntimeError('扩展实验需要CUDA。')
    print(f'扩展正式结果：{out}\n临时目录：{scratch}',flush=True)
    for method,settings in EXPANDED_COMPARISON_PARAMETERS.items():
        for setting in range(len(settings)):
            (scratch/f'{method}_p{setting}').mkdir(exist_ok=True)
    completed = 0
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=COMPARISON_PREP_WORKERS) as pool:
        pending = [pool.submit(_expanded_prepare,record,i,scratch) for i,record in enumerate(records)]
        for future in as_completed(pending):
            future.result()
            completed += 1
            if completed%20==0 or completed==len(records):
                print(f'扩展预处理 {completed}/{len(records)}，每图16种参数设置',flush=True)
    summaries = json.loads((source/'已完成组实测指标.json').read_text(encoding='utf-8'))
    selections,trial_rows = {},[]
    for method,settings in EXPANDED_COMPARISON_PARAMETERS.items():
        options = []
        for setting,parameters0 in enumerate(settings):
            key = f'{method}_p{setting}'
            coding = _expanded_coding(records,scratch,key,method)
            root,count = _comparison_export(records,scratch,key,coding)
            if count!=510:
                raise ValueError('扩展方法训练裁块数量不同。')
            trial_key = f'{key}_s{COMPARISON_SEEDS[0]}'
            trial_folder = out/'模型'/trial_key
            trial_folder.mkdir(parents=True,exist_ok=True)
            metric_path = trial_folder/'验证集实测指标.json'
            if metric_path.exists():
                metrics = json.loads(metric_path.read_text(encoding='utf-8'))
            else:
                print(f'仅训练和验证：{trial_key}',flush=True)
                metrics = _ablation_train_detect(root,scratch,out,trial_key,records,weights,
                    seed=COMPARISON_SEEDS[0],prediction_floor=COMPARISON_PREDICTION_FLOOR,evaluate_test=False)
            json_write(trial_folder/'预处理设置.json',{'method':method,'parameters':parameters0,'encoding':coding})
            option = {'method':method,'setting':setting,'parameters':parameters0,'encoding':coding,
                       'trial_key':trial_key,**metrics}
            trial_rows.append(option)
            options.append(option)
            _pf_csv(out/'验证集参数选择记录.csv',trial_rows)
            print(f'验证完成 {trial_key}：AP50={metrics["validation_ap50"]:.4f}',flush=True)
        best = max(options,key=lambda r:(r['validation_ap50'],r['yolo_validation_recall'],-r['setting']))
        selections[method] = best
        json_write(out/'验证集选定参数.json',selections)
        print(f'验证集选定 {method} 参数档 {best["setting"]}',flush=True)
        root = scratch/'yolo_data'/f'{method}_p{best["setting"]}'
        for seed in COMPARISON_SEEDS:
            key = f'{method}_s{seed}'
            folder = out/'模型'/key
            folder.mkdir(parents=True,exist_ok=True)
            saved = folder/'实测指标.json'
            if saved.exists():
                summary = json.loads(saved.read_text(encoding='utf-8'))
            else:
                if seed==COMPARISON_SEEDS[0]:
                    trial_folder = out/'模型'/best['trial_key']
                    for filename in ('yolo11n_last.pt','training.csv','training_args.yaml',
                                     'yolo_validation_predictions.json','yolo_validation_thresholds.csv'):
                        shutil.copy2(trial_folder/filename,folder/filename)
                    validation_metrics = {k:best[k] for k in ('yolo_threshold','yolo_validation_recall',
                        'yolo_validation_normal_alerts_per_image','validation_ap50')}
                    metrics = _expanded_test_checkpoint(records,root,out,key,folder/'yolo11n_last.pt',validation_metrics)
                else:
                    print(f'选定参数的独立训练与测试：{key}',flush=True)
                    metrics = _ablation_train_detect(root,scratch,out,key,records,weights,
                        seed=seed,prediction_floor=COMPARISON_PREDICTION_FLOOR)
                    metrics['train_tiles'] = 510
                summary = _comparison_evaluate(records,out,method,seed,metrics)
            summaries.append(summary)
            json_write(folder/'预处理设置.json',{'method':method,'parameters':best['parameters'],'encoding':best['encoding']})
            json_write(out/'已完成组实测指标.json',summaries)
            print(f'扩展测试完成 {key}：Recall={summary["yolo_recall"]:.4f} AP50={summary["ap50"]:.4f} '
                  f'FP/normal={summary["yolo_normal_alerts_per_image"]:.4f}',flush=True)
    primary = _expanded_outputs(out,records,summaries,selections,trial_rows)
    # 最后再次按原图哈希、历史划分和标签校验，避免长运行期间数据被修改。
    verified = _ablation_records()
    if hashlib.sha256(json.dumps(verified,sort_keys=True).encode()).hexdigest()!=current_hash:
        raise ValueError('运行过程中数据发生修改，结果需重新核验。')
    json_write(out/'完成核验.json',{'completed_at':datetime.now().isoformat(),'total_methods':16,
        'new_methods':8,'new_training_runs':32,'new_selected_test_runs':24,'old_test_runs_reused':24,
        'test_targets':43,'training_tiles':510,'parameter_selection_on_validation_only':True,
        'primary_methods':primary,'parameters_sha256':fingerprint,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    resolved = scratch.resolve(strict=True)
    if resolved.parent!=base.resolve() or not resolved.name.startswith('run_'):
        raise ValueError('扩展临时目录超出范围。')
    shutil.rmtree(resolved)
    print(f'扩展对比全部完成：{out}',flush=True)
    return out


def _census_prepare_training(record,index,root,coding,selections,scorer):
    """恢复模型训练时的逐图输入，给训练原图导出全部滑窗用于存在性复核。"""
    z,_ = read(record['depth_path'])
    images,diagnostic = _comparison_baselines(z)
    if not diagnostic['converged']:
        raise RuntimeError('全库复核的RPCA未收敛：'+record['sample_id'])
    images['clahe'] = images['row_median']
    feat = features(z)
    predictions,labels = detect_split(feat,PROPOSAL_THRESHOLD,PROPOSAL_LOW_RATIO,MIN_PROPOSAL_AREA)
    vectors = region_features(feat,predictions,labels)
    scores = score_rows([{'vectors':vectors}],scorer['model'])[0]
    _,increment = enhancement_maps(feat,predictions,scores,scorer['threshold'])
    images['full'] = feat['residual']+increment
    for method,selection in selections.items():
        images[method] = _expanded_filter(z,method,selection['parameters'])
    for method,image in images.items():
        encoded = _comparison_encoding(image,method,coding[method])
        _ablation_export_tiles(encoded,record,index,root/method,1.,inference_only=True,encoded=True)
    return {'sample_id':record['sample_id'],'rpca':diagnostic,
            'methods':len(images),'input_shape':list(z.shape)}


def _census_prediction_rows(records,saved,threshold,method,seed):
    by_id = {row['sample_id']:np.array(row['boxes_xyxy_confidence'],dtype=float).reshape(-1,5) for row in saved}
    image_rows,instance_rows = [],[]
    for record in records:
        if record['sample_id'] not in by_id:
            raise ValueError('复核缺少原图预测：'+record['sample_id'])
        detail = _ablation_image_detail(record,by_id[record['sample_id']],threshold)
        detected = set(json.loads(detail['matched_instance_ids']))
        image_rows.append({'method':method,'seed':seed,'sample_id':record['sample_id'],
            'split':record['split'],'kind':record['kind'],'interference':record['interference'],
            'filename':Path(record['depth_path']).name,**detail})
        for instance in record['instances']:
            instance_rows.append({'method':method,'seed':seed,'sample_id':record['sample_id'],
                'instance_id':instance['instance_id'],'split':record['split'],'interference':record['interference'],
                'morphology':json.loads(instance['morphologies'])[0],
                'detected':int(instance['instance_id'] in detected)})
    return image_rows,instance_rows


def _census_outputs(out,records,image_rows,instance_rows,methods,protocol):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = {**dict(COMPARISON_METHODS),**EXPANDED_METHOD_LABELS}
    images = pd.DataFrame(image_rows)
    levels = ('low','medium','high')
    partitions = ('validation','test','all','train')
    counts,each_run = [],[]
    for partition in partitions:
        selected_records = [r for r in records if partition=='all' or r['split']==partition]
        for level in (*levels,'unlabelled'):
            selected = [r for r in selected_records if r['interference']==level]
            counts.append({'partition':partition,'interference':level,'images':len(selected),
                           'targets':sum(len(r['instances']) for r in selected)})
        for method in methods:
            for seed in COMPARISON_SEEDS:
                subset = images[(images.method==method)&(images.seed==seed)]
                if partition!='all':
                    subset = subset[subset.split==partition]
                for level in levels:
                    group = subset[subset.interference==level]
                    matched,total = int(group.matched_at_iou_50.sum()),int(group.targets.sum())
                    each_run.append({'partition':partition,'method':method,'seed':seed,'interference':level,
                        'images':len(group),'matched':matched,'targets':total,'recall':matched/total if total else None})
    _pf_csv(out/'分组样本数量.csv',counts)
    _pf_csv(out/'分组逐次指标.csv',each_run)
    frame = pd.DataFrame(each_run)
    aggregates = []
    display_tables = {}
    labels = {'low':'Low','medium':'Moderate','high':'High'}
    for partition in partitions:
        display = []
        for method in methods:
            row = {'Method':names[method]}
            for level in levels:
                group = frame[(frame.partition==partition)&(frame.method==method)&(frame.interference==level)]
                mean,deviation = float(group.recall.mean()),float(group.recall.std(ddof=1))
                if len(group)!=len(COMPARISON_SEEDS) or group.targets.nunique()!=1:
                    raise ValueError('分层复核随机种子或实例数不一致。')
                aggregates.append({'partition':partition,'method':method,'interference':level,
                    'images':int(group.images.iloc[0]),'targets':int(group.targets.iloc[0]),
                    'recall_mean':mean,'recall_std':deviation,
                    'matched_by_seed':json.dumps(dict(zip(group.seed.astype(str),group.matched.astype(int))))})
                row[f'{labels[level]} recall (%)'] = f'{mean*100:.2f} ± {deviation*100:.2f}'
            display.append(row)
        display_tables[partition] = display
        _pf_csv(out/f'Table_{partition}_Interference_recall.csv',display)
    _pf_csv(out/'分组汇总指标.csv',aggregates)
    _pf_csv(out/'逐图复核.csv',image_rows)
    _pf_csv(out/'逐实例复核.csv',instance_rows)
    # 对全部原图的总指标另行保留，包括没有干扰等级标注的正常图。
    overall = []
    for partition in partitions:
        for method in methods:
            for seed in COMPARISON_SEEDS:
                selected = images[(images.method==method)&(images.seed==seed)]
                if partition!='all':
                    selected = selected[selected.split==partition]
                normal = selected[selected.kind=='normal']
                total,matched = int(selected.targets.sum()),int(selected.matched_at_iou_50.sum())
                overall.append({'partition':partition,'method':method,'seed':seed,'images':len(selected),
                    'targets':total,'matched':matched,'recall':matched/total,
                    'normal_images':len(normal),'normal_fp_per_image':float(normal.evaluated_boxes.mean())})
    _pf_csv(out/'全图总指标含正常图.csv',overall)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'savefig.facecolor':'white'}):
        fig,axes = plt.subplots(1,3,figsize=(12.3,6.5),sharey=True)
        for ax,partition,title in zip(axes,('validation','test','all'),
                ('Validation (calibration set)','Test (held-out set)','Full library (includes training)')):
            matrix = np.array([[next(r['recall_mean'] for r in aggregates
                                if r['partition']==partition and r['method']==method and r['interference']==level)*100
                                for level in levels] for method in methods])
            grid = ax.imshow(matrix,cmap='YlGnBu',vmin=0,vmax=100,aspect='auto')
            for i,row in enumerate(matrix):
                for j,value in enumerate(row):
                    ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=6.5,
                            color='white' if value>65 else '#263238')
            targets = [next(r['targets'] for r in counts if r['partition']==partition and r['interference']==level)
                       for level in levels]
            ax.set_xticks(range(3),[f'{labels[level]}\n(n = {n})' for level,n in zip(levels,targets)])
            ax.set_title(title,fontsize=9)
        axes[0].set_yticks(range(len(methods)),[names[key] for key in methods])
        fig.tight_layout(rect=(0,0,.95,1),pad=.7,w_pad=.8)
        color_axis = fig.add_axes((.96,.16,.012,.65))
        fig.colorbar(grid,cax=color_axis,label='Instance recall (%)')
        fig.savefig(out/'Fig_Validation_Test_Full_Interference.png',dpi=PAPER_DPI)
        fig.savefig(out/'Fig_Validation_Test_Full_Interference.pdf')
        plt.close(fig)
    lines = ['# 16方法的验证集、测试集与全库分层复核', '',
        '使用此前已训练的48个YOLO11n检查点，每个方法对应三个随机种子。'
        '阈值沿用此前验证集正常图报警预算下选定的值，各干扰等级不重新调阈值。'
        'IoU≥0.50整图一对一匹配，滑窗映射回原图后去重。', '',
        '验证集与测试集使用已保存的整图预测，训练集新做全幅滑窗推理，覆盖所有训练原图的全部窗口。'
        '训练集推理不只包含原来的510个监督裁块，避免漏掉未选作监督训练的图像区域。', '',
        '干扰等级是图像级标签，同一图的所有目标实例沿用该标签。全库271张图中，'
        '150张缺陷图具有低/中/高标签，121张正常图无干扰标签。'
        '正常图保留在全图复核中，三级召回率按214个目标气泡分组统计。', '',
        '全库 = 训练集 + 验证集 + 测试集。它包含参与训练的样本，反映当前库的拟合及检出情况。'
        '验证集曾用于参数和置信度阈值选择，验证结果反映校准集表现。'
        '测试集维持原有冻结划分，独立样本数量保持53张、43个目标气泡。', '']
    for partition,title in [('validation','验证集'),('test','测试集'),('all','全库')]:
        denominator = [next(r['targets'] for r in counts if r['partition']==partition and r['interference']==level)
                       for level in levels]
        lines += [f'## {title}', '',
            f'低/中/高干扰目标实例数分别为{denominator[0]}/{denominator[1]}/{denominator[2]}。'
            '结果为三个种子的平均召回率±样本标准差，单位%。', '',
            '| Method | Low | Moderate | High |','|---|---:|---:|---:|']
        lines += ['| '+' | '.join(row.values())+' |' for row in display_tables[partition]]
        lines.append('')
    lines += ['## 文件读取', '',
        '- Table_validation、Table_test和Table_all为三张英文汇总表。Table_train另存训练集结果。',
        '- 分组逐次指标包含每个种子的真实匹配数、实例数与召回率，分组汇总指标包含均值和标准差。',
        '- 逐图复核和逐实例复核可追溯具体命中位置及实例ID，训练集原始预测另保存在训练集整图预测目录。',
        '- 全图总指标含正常图.csv保留各集合的正常图平均报警数。', '',
        '增加全库复核没有新增独立测试样本。需要更大规模的泛化评价时，可使用新增独立数据，'
        '或重新预先设计原图级交叉验证并从头训练全部对比方法。', '']
    (out/'分层复核说明与结果.md').write_text('\n'.join(lines),encoding='utf-8')
    return aggregates


def paper_comparison_census_run():
    import os
    import shutil
    import torch
    from ultralytics import YOLO
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from threadpoolctl import threadpool_limits
    records = _ablation_records()
    expanded = COMPARISON_CENSUS_SOURCE
    protocol0 = json.loads((expanded/'实验协议.json').read_text(encoding='utf-8'))
    source = Path(protocol0['parameters']['source'])
    original = json.loads((source/'实验协议.json').read_text(encoding='utf-8'))
    records_hash = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    if records_hash!=protocol0['parameters']['records_sha256'] or CORE_FINGERPRINT!=protocol0['parameters']['core_fingerprint']:
        raise ValueError('分层复核的数据、标签或核心算法与已训练模型不一致。')
    checks = {'median_size':COMPARISON_MEDIAN_SIZE,'pca_rank':COMPARISON_PCA_RANK,
        'rpca_lambda_scale':COMPARISON_RPCA_LAMBDA_SCALE,'rpca_tolerance':COMPARISON_RPCA_TOLERANCE,
        'rpca_max_iterations':COMPARISON_RPCA_MAX_ITERATIONS,'clahe_clip':COMPARISON_CLAHE_CLIP,
        'clahe_grid':list(COMPARISON_CLAHE_GRID),'unsharp_sigma':COMPARISON_UNSHARP_SIGMA,
        'unsharp_gain':COMPARISON_UNSHARP_GAIN,'tile':ABLATION_YOLO_TILE,'overlap':ABLATION_TILE_OVERLAP,
        'batch':ABLATION_YOLO_BATCH,'stride':STRIDE}
    for key,value in checks.items():
        if original['parameters'][key]!=value:
            raise ValueError('分层复核与训练预处理设置不同：'+key)
    methods = [key for key,_ in COMPARISON_METHODS if key!='full']+list(EXPANDED_COMPARISON_PARAMETERS)+['full']
    selections = json.loads((expanded/'验证集选定参数.json').read_text(encoding='utf-8'))
    coding = json.loads((source/'Encoding_ranges.json').read_text(encoding='utf-8'))
    coding.update({method:selection['encoding'] for method,selection in selections.items()})
    out = expanded/'验证测试全库分层复核'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    base = Path(tempfile.gettempdir())/'tire_comparison_census'
    base.mkdir(exist_ok=True)
    (base/'Ultralytics').mkdir(exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(base)
    os.environ['WANDB_MODE'] = 'disabled'
    scratch = Path(tempfile.mkdtemp(prefix='run_',dir=base))
    protocol = {'source':str(expanded),'old_methods_source':str(source),'created_at':datetime.now().isoformat(),
        'records_sha256':records_hash,'core_fingerprint':CORE_FINGERPRINT,'methods':methods,
        'seeds':list(COMPARISON_SEEDS),'model_retraining':False,'thresholds_recalibrated':False,
        'temporary_workspace':str(scratch),'match_iou':ABLATION_DETECTION_IOU,
        'new_training_prediction_scope':'all training original images, all sliding windows',
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    json_write(out/'实验协议.json',protocol)
    json_write(out/'固定数据划分.json',records)
    print(f'全库分层复核正式目录：{out}',flush=True)
    folders,metadata = {},{}
    image_rows,instance_rows = [],[]
    for method in methods:
        for seed in COMPARISON_SEEDS:
            folder = (expanded if method in selections else source)/'模型'/f'{method}_s{seed}'
            metrics = json.loads((folder/'实测指标.json').read_text(encoding='utf-8'))
            folders[method,seed] = folder
            metadata[method,seed] = metrics
            for part in ('validation','test'):
                saved = json.loads((folder/f'yolo_{part}_predictions.json').read_text(encoding='utf-8'))
                selected = [r for r in records if r['split']==part]
                a,b = _census_prediction_rows(selected,saved,metrics['yolo_threshold'],method,seed)
                image_rows.extend(a)
                instance_rows.extend(b)
    # 立即保存已有验证/测试的真实复核结果，随后补全训练库。
    _pf_csv(out/'验证测试_逐图复核.csv',image_rows)
    _pf_csv(out/'验证测试_逐实例复核.csv',instance_rows)
    train_indices = [i for i,r in enumerate(records) if r['split']=='train']
    for method in methods:
        (scratch/method/'images'/'train').mkdir(parents=True)
    scorer = joblib.load(source/'模型'/'full'/'candidate.joblib')
    diagnostics = []
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=COMPARISON_PREP_WORKERS) as pool:
        futures = [pool.submit(_census_prepare_training,records[i],i,scratch,coding,selections,scorer) for i in train_indices]
        for future in as_completed(futures):
            diagnostics.append(future.result())
            if len(diagnostics)%20==0 or len(diagnostics)==len(train_indices):
                print(f'训练库全滑窗输入恢复 {len(diagnostics)}/{len(train_indices)}，每图16方法',flush=True)
    _pf_csv(out/'训练库输入恢复核验.csv',diagnostics)
    prediction_folder = out/'训练集整图预测'
    prediction_folder.mkdir()
    from ultralytics.utils import SETTINGS
    SETTINGS.update({'sync':False,'runs_dir':str(scratch/'runs'),'datasets_dir':str(scratch/'datasets')})
    torch.set_num_threads(2)
    for method in methods:
        for seed in COMPARISON_SEEDS:
            print(f'训练库推理 {method} seed={seed}',flush=True)
            folder = folders[method,seed]
            model = YOLO(str(folder/'yolo11n_last.pt'))
            predictions = _ablation_yolo_predict(model,scratch/method,'train',records,train_indices,
                                                confidence=COMPARISON_PREDICTION_FLOOR)
            selected = [records[i] for i in train_indices]
            saved = [{'sample_id':r['sample_id'],'boxes_xyxy_confidence':p.tolist()} for r,p in zip(selected,predictions)]
            json_write(prediction_folder/f'{method}_s{seed}.json',saved)
            a,b = _census_prediction_rows(selected,saved,metadata[method,seed]['yolo_threshold'],method,seed)
            image_rows.extend(a)
            instance_rows.extend(b)
            del model
            torch.cuda.empty_cache()
            print(f'训练库完成 {method} seed={seed}，检出{sum(r["detected"] for r in b)}/{len(b)}',flush=True)
    aggregates = _census_outputs(out,records,image_rows,instance_rows,methods,protocol)
    if len(image_rows)!=len(records)*len(methods)*len(COMPARISON_SEEDS):
        raise ValueError('全库逐图复核数量不完整。')
    expected_instances = sum(len(r['instances']) for r in records)*len(methods)*len(COMPARISON_SEEDS)
    if len(instance_rows)!=expected_instances:
        raise ValueError('全库逐实例复核数量不完整。')
    for method in methods:
        for level in ('low','medium','high'):
            selected = [r for r in aggregates if r['method']==method and r['interference']==level]
            full = next(r for r in selected if r['partition']=='all')
            for seed in COMPARISON_SEEDS:
                parts = [r for r in selected if r['partition'] in ('train','validation','test')]
                if sum(json.loads(r['matched_by_seed'])[str(seed)] for r in parts)!=json.loads(full['matched_by_seed'])[str(seed)]:
                    raise ValueError('全库与分集合匹配数加和不一致。')
    current = _ablation_records()
    if hashlib.sha256(json.dumps(current,sort_keys=True).encode()).hexdigest()!=records_hash:
        raise ValueError('复核过程中原始数据或标签发生变化。')
    json_write(out/'完成核验.json',{'completed_at':datetime.now().isoformat(),'model_count':48,
        'images_per_model':len(records),'targets_per_model':214,'image_evaluations':len(image_rows),
        'instance_evaluations':len(instance_rows),'new_independent_test_images':0,
        'train_predictions_new':True,'validation_and_test_predictions_reused':True,
        'all_equals_train_plus_validation_plus_test':True,'thresholds_frozen':True,
        'raw_data_and_split_verified':True,'dpi':PAPER_DPI})
    resolved = scratch.resolve(strict=True)
    if resolved.parent!=base.resolve() or not resolved.name.startswith('run_'):
        raise ValueError('全库复核临时目录超出范围。')
    shutil.rmtree(resolved)
    print(f'16方法验证/测试/全库分层复核完成：{out}',flush=True)
    return out


def paper_comparison_overall_run():
    """从冻结整图预测重算指定方法的总体R/AP50/正常图FP，不按干扰分层。"""
    import pandas as pd
    source = Path(COMPARISON_OVERALL_SOURCE)
    protocol = json.loads((source/'实验协议.json').read_text(encoding='utf-8'))
    records = json.loads((source/'固定数据划分.json').read_text(encoding='utf-8'))
    audit = json.loads((source/'模型与阈值来源核验.json').read_text(encoding='utf-8'))
    lookup = {(row['method'],row['seed']):row for row in audit}
    names = {**dict(COMPARISON_METHODS),**EXPANDED_METHOD_LABELS}
    out = source/'整体指标补充'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    results,counts = [],[]
    previous = pd.read_csv(source/'全图总指标含正常图.csv')
    source_hashes = []
    for partition in ('validation','test','all'):
        selected = [row for row in records if partition=='all' or row['split']==partition]
        counts.append({'partition':partition,'images':len(selected),
            'normal_images':sum(row['kind']=='normal' for row in selected),
            'bubble_instances':sum(len(row['instances']) for row in selected)})
    for method in COMPARISON_OVERALL_METHODS:
        for seed in COMPARISON_SEEDS:
            reference = lookup[method,seed]
            folder = Path(reference['weight_path']).parent
            combined = {}
            for part in ('train','validation','test'):
                path = (source/'训练集整图预测'/f'{method}_s{seed}.json' if part=='train'
                        else folder/f'yolo_{part}_predictions.json')
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if part!='train' and digest!=reference[f'{part}_predictions_sha256']:
                    raise ValueError('预测文件已偏离冻结复核记录：'+str(path))
                source_hashes.append({'method':method,'seed':seed,'partition':part,
                                      'path':str(path),'sha256':digest})
                saved = json.loads(path.read_text(encoding='utf-8'))
                for row in saved:
                    if row['sample_id'] in combined:
                        raise ValueError('不同集合出现重复预测原图。')
                    combined[row['sample_id']] = np.array(row['boxes_xyxy_confidence'],dtype=float).reshape(-1,5)
            if len(combined)!=len(records):
                raise ValueError('全库预测图像数量不完整。')
            for partition in ('validation','test','all'):
                selected = [row for row in records if partition=='all' or row['split']==partition]
                predictions = [combined[row['sample_id']] for row in selected]
                metrics = _ablation_detector_metrics(selected,predictions,reference['frozen_confidence_threshold'])
                ap50 = _comparison_average_precision(selected,predictions,.50)
                check = previous[(previous.partition==partition)&(previous.method==method)&(previous.seed==seed)].iloc[0]
                if metrics['matched']!=check.matched or abs(metrics['normal_alerts_per_image']-check.normal_fp_per_image)>1e-12:
                    raise ValueError('总体指标与分层复核结果不一致。')
                if partition=='test':
                    frozen = json.loads((folder/'实测指标.json').read_text(encoding='utf-8'))
                    if abs(ap50-frozen['ap50'])>1e-12:
                        raise ValueError('重算AP50与既有测试指标不一致。')
                results.append({'partition':partition,'method':method,'seed':seed,
                    'threshold':reference['frozen_confidence_threshold'],'recall':metrics['recall'],
                    'ap50':ap50,'fp_per_normal_image':metrics['normal_alerts_per_image'],
                    'matched':metrics['matched'],'targets':metrics['targets'],'images':len(selected),
                    'normal_images':sum(row['kind']=='normal' for row in selected)})
            print(f'总体指标完成 {method} seed={seed}',flush=True)
    _pf_csv(out/'Overall_metrics_by_seed.csv',results)
    _pf_csv(out/'Dataset_counts.csv',counts)
    data = pd.DataFrame(results)
    lines = ['# 九种方法的不分干扰等级总体评价', '',
        '所有结果为三个随机种子的均值±样本标准差。Recall与AP50按IoU≥0.50评价。'
        'Recall和FP使用每个模型此前验证集选定的固定阈值，AP50通过完整集合预测的101点插值计算。'
        'FP表示每张正常图的平均误报框数。全库AP50重新合并所有原图预测计算，未平均分集合AP。', '',
        '验证集已参与参数及阈值选择，全库包含训练样本。综合集沿用前文定义，为训练、验证和测试三个集合的并集。', '']
    numeric = []
    for partition,title in [('validation','验证集'),('test','测试集'),('all','综合集（全库）')]:
        rows = []
        for method in COMPARISON_OVERALL_METHODS:
            subset = data[(data.partition==partition)&(data.method==method)]
            row = {'Method':names[method]}
            for field,label,factor in [('recall','Recall (%)',100),('ap50','AP50 (%)',100),
                                       ('fp_per_normal_image','FP / normal image',1)]:
                mean,deviation = float(subset[field].mean()),float(subset[field].std(ddof=1))
                row[label] = f'{mean*factor:.2f} ± {deviation*factor:.2f}'
                numeric.append({'partition':partition,'method':method,'metric':field,'mean':mean,'std':deviation})
            rows.append(row)
        _pf_csv(out/f'Table_{partition}_Overall_metrics.csv',rows)
        count = next(row for row in counts if row['partition']==partition)
        lines += [f'## {title}', '',
            f"共{count['images']}张图、{count['bubble_instances']}个气泡实例、{count['normal_images']}张正常图。", '',
            '| Method | Recall (%) | AP50 (%) | FP / normal image |','|---|---:|---:|---:|']
        lines.extend('| '+' | '.join(row.values())+' |' for row in rows)
        lines.append('')
    _pf_csv(out/'Overall_metrics_summary_numeric.csv',numeric)
    (out/'总体指标说明与结果.md').write_text('\n'.join(lines),encoding='utf-8')
    json_write(out/'完成核验.json',{'completed_at':datetime.now().isoformat(),'methods':9,'seeds':3,
        'partition_method_seed_rows':len(results),'prediction_sources':source_hashes,
        'test_ap_matches_frozen_results':True,'all_recalls_and_fp_match_census':True,
        'full_library_ap_recomputed':True,'thresholds_unchanged':True,'model_retraining':False})
    print(f'总体指标正式输出：{out}',flush=True)
    return out


def paper_framework_examples_run():
    """导出同一原图的模式、补偿、增强空间图，全部保持原图宽高供手工裁剪。"""
    import shutil
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from scipy.ndimage import uniform_filter
    from threadpoolctl import threadpool_limits
    records = _ablation_records()
    selected = [(r,[i for i in r['instances'] if json.loads(i['morphologies'])==['broad_shallow']])
                for r in records if r['interference']=='high']
    selected = [(r,targets) for r,targets in selected if targets]
    if not selected:
        raise ValueError('没有图像级高干扰且实例为低隆起的样本。')
    bundle = joblib.load(FRAMEWORK_EXAMPLE_MODEL)
    if bundle.get('core_fingerprint') not in COMPATIBLE_CORE_FINGERPRINTS:
        raise ValueError('框架示例评分模型与当前算法指纹不匹配。')
    out = FRAMEWORK_EXAMPLE_OUTPUT/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    palette = colormaps[FRAMEWORK_EXAMPLE_COLORMAP]
    invalid_color = np.array([233,237,240],dtype='uint8')
    def nice_limits(values):
        values = values[np.isfinite(values)]
        if not len(values):
            return (-1.,1.)
        low,high = np.percentile(values,FRAMEWORK_EXAMPLE_QUANTILES)
        if high<=low:
            high = low+1.
        width = high-low
        step0 = width/6
        power = 10**np.floor(np.log10(max(step0,1e-9)))
        step = next(v*power for v in (1.,2.,2.5,5.,10.) if v*power>=step0)
        return float(np.floor(low/step)*step),float(np.ceil(high/step)*step)
    def save_color(path,values,limits,valid):
        low,high = limits
        # 逐行着色，避免全分辨率RGBA浮点缓存占用过高。
        rgb = np.empty((*values.shape,3),dtype='uint8')
        for row in range(len(values)):
            normalized = np.clip((np.nan_to_num(values[row],nan=low)-low)/max(high-low,1e-12),0,1)
            rgb[row] = palette(normalized,bytes=True)[:,:3]
            rgb[row,~valid[row]] = invalid_color
        Image.fromarray(rgb).save(path,dpi=(1200,1200))
    def expand(values,shape):
        return np.repeat(np.repeat(values,STRIDE,axis=0),STRIDE,axis=1)[:shape[0],:shape[1]]
    manifest,all_instances = [],[]
    for number,(record,targets) in enumerate(selected,1):
        name = Path(record['depth_path']).stem
        folder = out/name
        folder.mkdir()
        for sub in ('00_Original_depth','01_Local_multi_scale_contrast','02_Noise_and_observation_support',
                    '03_Compensated_geometry','04_Bounded_positive_evidence_increment',
                    '05_Enhanced_representation_and_increment'):
            (folder/sub).mkdir()
        raw_path = Path(record['depth_path'])
        copied = folder/'00_Original_depth'/raw_path.name
        shutil.copy2(raw_path,copied)
        if hashlib.sha256(copied.read_bytes()).hexdigest()!=record['depth_sha256']:
            raise ValueError('原始深度副本校验失败：'+name)
        raw = tifffile.imread(raw_path).astype('float32')
        raw[~np.isfinite(raw)] = np.nan
        for value in INVALID_VALUES:
            raw[raw==value] = np.nan
        valid = np.isfinite(raw)
        z,shape = read(raw_path)
        with threadpool_limits(limits=1):
            feat = features(z)
            predictions,labels = detect_split(feat,PROPOSAL_THRESHOLD,PROPOSAL_LOW_RATIO,MIN_PROPOSAL_AREA)
            vectors = region_features(feat,predictions,labels)
            scores = score_rows([{'vectors':vectors}],bundle['model'])[0]
            gate,increment = enhancement_maps(feat,predictions,scores,bundle['threshold'])
            x,maps,pattern_noise,_ = _pd_maps(z)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            centered = raw-np.nanmedian(raw,axis=0)
        compensated = raw-expand(feat['common'][:,None],(shape[0],1))
        residual = compensated-np.repeat(feat['static'],STRIDE)[:shape[1]][None,:]
        if not POSITIVE_DEPTH_IS_BULGE:
            centered = -centered
            residual = -residual
        positive = np.maximum(feat['amplitude'],0)
        support_stack = [uniform_filter(np.isfinite(x).astype('float32'),
                         size=(max(3,int(2*sy+1)),max(3,int(2*sx+1))),mode='constant') for sy,sx in PATTERN_SCALES]
        preferred = np.argmax(np.where(np.isfinite(maps),maps,-np.inf),axis=0)
        support = np.take_along_axis(np.stack(support_stack),preferred[None],axis=0)[0]
        delta_full = expand(increment,shape)
        enhanced = residual+delta_full
        absolute_limits = nice_limits(np.r_[raw[::8,::8].ravel(),compensated[::8,::8].ravel()])
        centered_limits = nice_limits(centered[::4,::4])
        geometry_limits = nice_limits(np.r_[residual[::4,::4].ravel(),enhanced[::4,::4].ravel()])
        noise_limits = (0.,max(.01,nice_limits(pattern_noise)[1]))
        evidence_limits = (0.,max(.01,nice_limits(positive)[1]))
        increment_limits = (0.,max(.1,float(np.ceil(np.nanmax(increment)*10)/10)))
        files = []
        def spatial(relative,values,limits,description,analysis_grid=False):
            source_values = expand(values,shape) if analysis_grid else values
            save_color(folder/relative,source_values,limits,valid)
            files.append({'file':relative,'description':description,'shape_hw':list(shape),
                          'color_limits':list(limits),'analysis_map_expanded':analysis_grid})
        spatial('00_Original_depth/Raw_depth_pseudocolor.png',raw,absolute_limits,'Original absolute depth')
        gray = np.clip((np.nan_to_num(raw,nan=absolute_limits[0])-absolute_limits[0])/
                       (absolute_limits[1]-absolute_limits[0])*255,0,255).astype('uint8')
        gray[~valid] = 0
        Image.fromarray(gray).save(folder/'00_Original_depth'/'Raw_depth_grayscale.png',dpi=(1200,1200))
        spatial('01_Local_multi_scale_contrast/Column_centered_depth_X.png',centered,centered_limits,
                'Column-centered original-pixel depth X for the pattern panel')
        spatial('02_Noise_and_observation_support/Local_fluctuation_N.png',pattern_noise,noise_limits,
                'Pattern-stage local high-frequency variation',True)
        spatial('02_Noise_and_observation_support/Valid_reference_support_U.png',support,(0.,1.),
                'Valid observation fraction at the locally strongest same-row contrast scale',True)
        spatial('03_Compensated_geometry/Residual_R.png',residual,geometry_limits,
                'Native-depth residual after subtracting repeated estimated common and static components')
        spatial('03_Compensated_geometry/Compensated_absolute_depth_Zc.png',compensated,absolute_limits,
                'Compensated absolute depth, same color range as original depth')
        spatial('04_Bounded_positive_evidence_increment/Positive_evidence_E.png',positive,evidence_limits,
                'Positive evidence selected by the original multi-scale score',True)
        spatial('04_Bounded_positive_evidence_increment/Spatial_gate_G.png',gate,(0.,1.),
                'Actual smooth spatial gate from the fixed candidate model',True)
        spatial('04_Bounded_positive_evidence_increment/Bounded_increment_delta.png',increment,increment_limits,
                'Actual bounded positive-evidence increment',True)
        spatial('05_Enhanced_representation_and_increment/Enhanced_residual_Renh.png',enhanced,geometry_limits,
                'Native-depth residual plus actual increment, same range as R')
        # 同一delta在框架的中间运算与最终输出位置出现，两个文件直接复制保持像素一致。
        shutil.copy2(folder/'04_Bounded_positive_evidence_increment'/'Bounded_increment_delta.png',
                     folder/'05_Enhanced_representation_and_increment'/'Increment_delta.png')
        files.append({'file':'05_Enhanced_representation_and_increment/Increment_delta.png',
                      'same_pixels_as':'04_Bounded_positive_evidence_increment/Bounded_increment_delta.png',
                      'shape_hw':list(shape),'color_limits':list(increment_limits)})
        instance_records = []
        blocked = np.zeros(shape,dtype=bool)
        for instance in record['all_instances']:
            a,b,c,d = [int(v) for v in json.loads(instance['bbox_xyxy'])]
            blocked[max(0,b):min(shape[0],d),max(0,a):min(shape[1],c)] = True
        for k,instance in enumerate(targets,1):
            a,b,c,d = [int(v) for v in json.loads(instance['bbox_xyxy'])]
            width = c-a
            core_a,core_c = a+int(.2*width),max(a+int(.2*width)+1,c-int(.2*width))
            guard = max(1,int(.1*width))
            reference_columns = np.zeros(shape[1],dtype=bool)
            reference_columns[max(0,a-width):max(0,a-guard)] = True
            reference_columns[min(shape[1],c+guard):min(shape[1],c+width)] = True
            background_values = centered[:,reference_columns].copy()
            background_values[blocked[:,reference_columns]] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                core = np.nanmedian(centered[:,core_a:core_c],axis=1)
                background = np.nanmedian(background_values,axis=1)
            stem = f'Instance_{k:02d}_{instance["instance_id"]}'
            write_csv(folder/'01_Local_multi_scale_contrast'/f'{stem}_curves.csv',
                ({'scan_row':row,'core_median':float(core[row]) if np.isfinite(core[row]) else '',
                  'same_row_background':float(background[row]) if np.isfinite(background[row]) else '',
                  'difference':float(core[row]-background[row]) if np.isfinite(core[row]-background[row]) else '',
                  'inside_bbox':int(b<=row<d)} for row in range(shape[0])),
                ['scan_row','core_median','same_row_background','difference','inside_bbox'])
            # 曲线沿扫描方向纵向展开，PNG宽高与空间图相同，CSV允许另行绘制横向曲线。
            fig,ax = plt.subplots(figsize=(shape[1]/200,shape[0]/200),dpi=200)
            scan = np.arange(shape[0])
            ax.plot(core,scan,color='#C77C2D',lw=1.1,label='Core median')
            ax.plot(background,scan,color='#2876A5',lw=1.,label='Same-row background')
            ax.fill_betweenx(scan,core,background,where=(scan>=b)&(scan<d),color='#E8AA68',alpha=.3)
            ax.axhspan(b,d,color='#D7EDE8',alpha=.25)
            ax.set_ylim(shape[0]-1,0)
            ax.set_xlabel('Column-centered depth (raw unit)')
            ax.set_ylabel('Scan row (pixel)')
            ax.legend(loc='upper right',frameon=False,fontsize=8)
            ax.grid(alpha=.12)
            fig.tight_layout(pad=1)
            fig.savefig(folder/'01_Local_multi_scale_contrast'/f'{stem}_Core_vs_background.png',dpi=200)
            plt.close(fig)
            row = {'image':raw_path.name,'instance_id':instance['instance_id'],'bbox_xyxy':[a,b,c,d],
                   'core_columns':[core_a,core_c],'reference_column_ranges':
                       [[max(0,a-width),max(0,a-guard)],[min(shape[1],c+guard),min(shape[1],c+width)]],
                   'curve_png':f'01_Local_multi_scale_contrast/{stem}_Core_vs_background.png',
                   'curve_csv':f'01_Local_multi_scale_contrast/{stem}_curves.csv'}
            instance_records.append(row)
            all_instances.append(row)
        legend_ranges = [('Original / compensated depth',absolute_limits),('Column-centered X',centered_limits),
            ('Residual R / enhanced Renh',geometry_limits),('Local variation N',noise_limits),
            ('Observation support U',(0.,1.)),('Positive evidence E',evidence_limits),
            ('Spatial gate G',(0.,1.)),('Increment delta',increment_limits)]
        fig,axes = plt.subplots(8,1,figsize=(7.2,7.5))
        for ax,(title,limits) in zip(axes,legend_ranges):
            ax.imshow(np.linspace(*limits,512)[None],cmap=FRAMEWORK_EXAMPLE_COLORMAP,
                      extent=(*limits,0,1),aspect='auto',vmin=limits[0],vmax=limits[1])
            ax.set_yticks([])
            ax.set_title(title,fontsize=9,loc='left')
            ax.set_xticks(np.linspace(*limits,5))
            ax.tick_params(axis='x',labelsize=7)
        fig.tight_layout(pad=.9)
        fig.savefig(folder/'Color_scales.png',dpi=220)
        plt.close(fig)
        np.savez_compressed(folder/'Analysis_grid_values.npz',column_centered=x,noise=pattern_noise,
            valid_support=support,residual=feat['residual'],positive_evidence=positive,gate=gate,
            increment=increment,enhanced=feat['residual']+increment,common=feat['common'],static=feat['static'])
        metadata = {'image':raw_path.name,'sample_id':record['sample_id'],'split':record['split'],
            'depth_source':str(raw_path),'normal_source':record['normal_path'],'original_shape_hw':list(shape),
            'original_sha256':record['depth_sha256'],'interference':'high','morphology':'Low-relief',
            'model_path':str(FRAMEWORK_EXAMPLE_MODEL),'candidate_threshold':bundle['threshold'],
            'colormap':FRAMEWORK_EXAMPLE_COLORMAP,'display_quantiles':list(FRAMEWORK_EXAMPLE_QUANTILES),
            'analysis_stride':STRIDE,'native_residual_definition':'raw original depth - repeated a - repeated S',
            'map_expansion':'analysis grid repeated nearest-neighbor by 4; cropped to original H,W',
            'spatial_files':files,'target_instances':instance_records,
            'enhanced_pixels':int(np.count_nonzero(increment)),'maximum_increment':float(np.max(increment)),
            'maximum_gate':float(np.max(gate)),'model_candidates':len(predictions)}
        json_write(folder/'Example_metadata.json',metadata)
        manifest.append({'folder':name,'image':raw_path.name,'height':shape[0],'width':shape[1],
                         'instances':len(targets),'split':record['split'],
                         'enhanced_grid_pixels':int(np.count_nonzero(increment)),
                         'maximum_increment':float(np.max(increment))})
        print(f'同源示例 {number}/{len(selected)} {name}，低隆起{len(targets)}个，增强格点{np.count_nonzero(increment)}',flush=True)
    _pf_csv(out/'Image_index.csv',manifest)
    json_write(out/'Instance_index.json',all_instances)
    text = ['# 高干扰低隆起气泡的同源框架图示例','',
        f'共{len(selected)}张原图、{len(all_instances)}个低隆起实例。按冻结标注的图像级high与实例级broad_shallow筛选。',
        '每张原图一个文件夹，同图全部模块使用相同原图与模型。原始TIFF为逐字节复制，SHA-256已核对。','',
        '00保存原始TIFF、灰度PNG、原始绝对深度伪彩色。01保存逐列中心化X与每实例核心/同行背景曲线。'
        '02保存模式阶段局部高频波动和有效观测比例。03保存补偿残差R及补偿绝对深度Zc。'
        '04保存实际E、G、delta。05保存实际增强残差及与04完全相同的delta。','',
        '所有空间PNG无坐标轴、无标题、无边框，宽高等于对应原始TIFF。曲线PNG也采用相同宽高，'
        '纵轴为扫描行，便于逐行对应，CSV记录全部扫描行，供自定裁剪或重画横向曲线。','',
        '全部空间强度图使用turbo色板，缺测为浅灰。原始深度与Zc共享范围，R与Renh共享范围，'
        '两个delta文件共享范围且像素相同。不同物理量分开设置范围，具体数值见Example_metadata.json与Color_scales.png。','',
        '补偿曲线和固定列基形由现有4×4中位数分析网格估计，逐块重复到原始坐标后从原始深度扣除，'
        'R与Renh保留原始像素细节。噪声、支持、E、G与delta由分析网格最近邻展开，输出尺寸不代表新的测量精度。',
        'Analysis_grid_values.npz保存用于这些证据图的实际浮点中间量。局部曲线来自该实例原始坐标，背景排除所有已标注框。','',
        '支持度U展示在模式阶段最强同行对比尺度下的有效观测比例，门控G则完全由正式增强函数计算。'
        '如果某图或实例没有通过门控，delta和G可为零，保留真实结果供挑选。',
        '筛选包含训练、验证和测试原图，这些图用于方法说明的实测展示，不能作为新增独立测试结果。','']
    (out/'使用说明.md').write_text('\n'.join(text),encoding='utf-8')
    json_write(out/'完成核验.json',{'images':len(selected),'instances':len(all_instances),
        'source_model_sha256':hashlib.sha256(FRAMEWORK_EXAMPLE_MODEL.read_bytes()).hexdigest(),
        'raw_copies_verified':True,'all_spatial_outputs_original_size':True,
        'completed_at':datetime.now().isoformat()})
    print(f'同源示例导出完成：{out}',flush=True)
    return out


CORE_FINGERPRINT = hashlib.sha256((''.join(inspect.getsource(f) for f in
 (read,smooth,compensate,features,detect_split,region_features,finite_med))
 + json.dumps({k:globals()[k] for k in CORE_PARAMETER_NAMES},sort_keys=True)).encode('utf-8')).hexdigest()
COMPATIBLE_CORE_FINGERPRINTS = {CORE_FINGERPRINT}
# 此版本仅增加显式消融选项，默认路径与历史冻结版本逐点一致。
# 新算法或参数改变指纹后，旧模型检查仍会拒绝装载。
if CORE_FINGERPRINT == 'ad822787d52ea8a36e4751d7ffa5b56ac84d859f5a41af17df2d04633df9d951':
    COMPATIBLE_CORE_FINGERPRINTS.add('1ac9773d0b4a1adf6af76b1225493f5b65fff5d966e781947f1cdac1e5cafa65')


if __name__ == '__main__':
    if RUN_MODE=='paper_framework_examples' or '--paper-framework-examples' in sys.argv:paper_framework_examples_run()
    elif RUN_MODE=='paper_comparison_overall' or '--paper-comparison-overall' in sys.argv:paper_comparison_overall_run()
    elif RUN_MODE=='paper_comparison_census' or '--paper-comparison-census' in sys.argv:paper_comparison_census_run()
    elif RUN_MODE=='paper_expanded_comparison' or '--paper-expanded-comparison' in sys.argv:paper_expanded_comparison_run()
    elif RUN_MODE=='paper_comparison' or '--paper-comparison' in sys.argv:paper_comparison_run()
    elif RUN_MODE=='paper_recall' or '--paper-recall' in sys.argv:paper_recall_run()
    elif RUN_MODE=='paper_ablation' or '--paper-ablation' in sys.argv:paper_ablation_run()
    elif RUN_MODE=='paper_render':paper_render_run()
    elif RUN_MODE=='paper_full':paper_full_run()
    elif RUN_MODE=='analysis':pattern_design_run()
    elif RUN_MODE=='mechanism':pattern_analysis_run()
    else:main()
