# BlurBall 最简版说明

本目录是仅保留 BlurBall 主流程的可运行、可调整代码版本。

## 一、你现在可以直接怎么跑

在 blurball_simp 目录下执行：

```bash
python main.py --config-name=train_blur
python main.py --config-name=eval_blurball detector.model_path=<模型权重路径>
python main.py --config-name=inference_blurball detector.model_path=<模型权重路径> +input_vid=<视频路径>
```

常用 1-step 推理参数示例：

```bash
python main.py --config-name=inference_blurball detector.model_path=<模型权重路径> +input_vid=<视频路径> detector.step=1 detector.postprocessor.score_threshold=0.7
```

## 二、目录结构总览

- main.py: Hydra 入口，负责读取配置并分发到 runner。
- configs: 所有训练/评估/推理配置与子模块配置。
- dataloaders: 数据读取、时序采样、热图生成、图像/序列变换。
- datasets: 数据集组织逻辑，目前只保留 tabletennis。
- detectors: 模型封装与后处理逻辑。
- losses: 训练损失定义与组合。
- models: BlurBall 网络结构与模型工厂。
- optimizers: 优化器与学习率调度器构建。
- runners: train/eval/inference 三种流程主控。
- trackers: 跨帧跟踪与目标筛选。
- utils: 通用工具、评估、可视化、热图与视频预处理。

## 三、configs 详细说明

configs 下文件：

- configs/global.yaml: 全局路径变量 WASB_ROOT。
- configs/train_blur.yaml: BlurBall 训练总配置入口。
- configs/eval_blurball.yaml: BlurBall 评估总配置入口。
- configs/inference_blurball.yaml: BlurBall 推理总配置入口。
- configs/model/blurball.yaml: BlurBall 模型结构与输入输出尺寸。
- configs/detector/blurball.yaml: 检测器配置，包含 step、阈值、后处理参数。
- configs/dataset/tabletennis.yaml: 乒乓球数据集路径、划分、比赛列表。
- configs/dataloader/default.yaml: 默认热图生成与 dataloader 参数。
- configs/dataloader/line.yaml: 线状模糊热图生成参数（BlurBall 常用）。
- configs/runner/train.yaml: 训练轮数、设备、测试/推理触发策略。
- configs/runner/eval.yaml: 通用评估 runner 参数。
- configs/runner/eval_blurball.yaml: BlurBall 专用评估参数。
- configs/runner/inference.yaml: 单视频推理 runner 参数。
- configs/tracker/online.yaml: 常规在线跟踪参数。
- configs/tracker/online_blur.yaml: 带模糊属性的在线跟踪参数。
- configs/transform/default.yaml: 数据增强与测试变换配置。

## 四、dataloaders 详细说明

dataloaders 下文件：

- dataloaders/__init__.py: 对外暴露 build_dataloader、图像/序列变换构建。
- dataloaders/dataset_loader.py: 核心 Dataset，负责读图、仿射变换、热图标签生成。
- dataloaders/img_transforms.py: 基础图像变换组件（ToTensor、Normalize 等）。
- dataloaders/seq_transforms.py: 序列级增强（随机翻转、裁剪等）。
- dataloaders/heatmaps/__init__.py: 热图生成器工厂入口。
- dataloaders/heatmaps/heatmaps.py: 点热图与线热图生成器实现。
- dataloaders/samplers/__init__.py: 采样器选择入口。
- dataloaders/samplers/samplers.py: Random/Match/Clip 采样器实现。

## 五、datasets 详细说明

datasets 下文件：

- datasets/__init__.py: 数据集工厂，当前仅保留 tabletennis。
- datasets/tabletennis.py: 读取 CSV 标注、构建序列样本、组织 train/test clips。

## 六、detectors 详细说明

detectors 下文件：

- detectors/__init__.py: 检测器工厂，当前仅暴露 BlurBallDetector。
- detectors/blurball_detector.py: 模型加载、前向推理、后处理调用、结果整理。
- detectors/blurball_postprocessor.py: 连通域/NMS 等后处理，输出球中心与模糊参数。
- detectors/postprocessor.py: 通用热图后处理工具（保留作兼容辅助）。
- detectors/deepball_postprocessor.py: 原多模型兼容后处理（保留作兼容辅助）。

## 七、losses 详细说明

losses 下文件：

- losses/__init__.py: 损失工厂，当前主用 heatmap。
- losses/heatmap.py: HeatmapLoss 封装，支持 mse/bce/wbce/focal 等子损失。
- losses/bce.py: BCE 损失实现。
- losses/wbce.py: 加权 BCE 损失实现。
- losses/focal_loss.py: Focal Loss 实现。
- losses/dice_loss.py: Dice Loss 实现。
- losses/combo_loss.py: 组合损失实现。
- losses/quality_focal_loss.py: Quality Focal Loss 实现。

## 八、models 详细说明

models 下文件：

- models/__init__.py: 模型工厂，当前仅保留 blurball 分支。
- models/blurball.py: BlurBall 主干网络实现（HRNet 风格多分支结构）。

## 九、optimizers 详细说明

optimizers 下文件：

- optimizers/__init__.py: 构建 optimizer 与 scheduler。
- optimizers/lr_schedulers.py: 自定义 MultiStepLRWithWarmUp 调度器。

## 十、runners 详细说明

runners 下文件：

- runners/__init__.py: runner 工厂，按配置分发 train/eval/eval_blurball/inference。
- runners/base.py: Runner 基类。
- runners/train_and_test.py: 训练主流程，含 checkpoint 保存与阶段评估调用。
- runners/runner_utils.py: train_epoch 与 test_epoch 的通用循环。
- runners/eval.py: 通用视频评估流程。
- runners/eval_blurball.py: BlurBall 专用评估流程（包含角度/长度评估）。
- runners/inference.py: 单视频推理流程，输出可视化与 traj.csv。

## 十一、trackers 详细说明

trackers 下文件：

- trackers/__init__.py: tracker 工厂。
- trackers/online.py: 基础在线跟踪，按得分与位移约束选目标。
- trackers/online_blur.py: BlurBall 在线跟踪，额外维护 angle 与 length。
- trackers/intra_frame_peak.py: 帧内 peak 跟踪策略实现（兼容保留）。

## 十二、utils 详细说明

utils 下文件：

- utils/__init__.py: 常用工具导出入口。
- utils/utils.py: 读图、建目录、保存 checkpoint、随机种子、基础张量工具。
- utils/image.py: 仿射变换、坐标映射、图像几何工具。
- utils/heatmap.py: 点/线热图与二值图生成函数。
- utils/dataclasses.py: Center 等数据结构定义。
- utils/vis.py: 绘制点位与生成视频。
- utils/evaluator.py: 常规指标评估（TP/FP/F1/Accuracy/RMSE）。
- utils/blur_evaluator.py: BlurBall 指标评估（含长度与角度误差）。
- utils/preprocess.py: 视频拆帧与去重预处理。

## 十三、你最常调整的地方

- 改数据路径与划分: configs/dataset/tabletennis.yaml。
- 改训练超参: configs/train_blur.yaml 与 configs/runner/train.yaml。
- 改模型结构参数: configs/model/blurball.yaml。
- 改推理速度与精度折中: configs/detector/blurball.yaml 的 step 与 score_threshold。
- 改输出目录: configs/global.yaml 和 train_blur/eval_blurball/inference_blurball 里的 hydra.run.dir。

## 十四、注意事项

- 当前代码默认使用 GPU（runner.device=cuda）。
- detector.model_path 需要指向可用权重文件。
- inference_blurball 需要传入 +input_vid。
- ZED 实时推理脚本依赖 ZED SDK 的 Python 绑定 pyzed.sl，需要先在本机安装好 ZED SDK。

## 十五、ZED 实时推理

在 blurball_simp 目录下运行：

```bash
python zed_realtime_inference.py --model-path <模型权重路径> --zed-resolution HD720 --zed-fps 30 --show
```

说明：

- `--model-path` 可以传单个权重文件，也可以传包含 `best_model.pth.tar` 的目录。
- 默认只在终端打印结果；加上 `--show` 会打开 OpenCV 画面窗口。
- 输出中的 `length` 和 `angle` 来自当前 blurball 后处理，其中 `angle` 为角度值，`length` 为热图坐标系下的模糊长度。
- 运行前请确保安装的是 `requirements.txt` 里的依赖版本，尤其是 `numpy==2.2.6`、`opencv-python==4.13.0.92` 和 `torch==2.5.1+cu121`；这套组合与 `pyzed` 的 NumPy 2.x 要求一致。
