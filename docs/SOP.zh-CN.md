# ICTC-VoltH 操作手册

[English](SOP.md) | 中文

从 DFT 数据到恒电势分子动力学，再到带电结构的电子结构，按顺序一步一步做。
数据要准备成什么样，见 [DATA_FORMAT.zh-CN.md](DATA_FORMAT.zh-CN.md)。
想先看一遍完整流程，用自带的三帧数据跑 [examples/wse2](../examples/wse2/README.md)，一张 GPU 上大约十分钟。

目录：

0. [总览](#0-总览)
1. [约定：符号、单位、名词](#1-约定符号单位名词)
2. [安装](#2-安装)
3. [开跑之前](#3-开跑之前)
4. [第 1 步：准备并检查数据](#4-第-1-步准备并检查数据)
5. [第 2 步：训练 H0](#5-第-2-步训练-h0)
6. [第 3 步：训练电荷锁](#6-第-3-步训练电荷锁)
7. [第 4 步：训练短程头](#7-第-4-步训练短程头)
8. [第 5 步：分子动力学](#8-第-5-步分子动力学)
9. [第 6 步：检查和分析轨迹](#9-第-6-步检查和分析轨迹)
10. [第 7 步：离线读出电子结构](#10-第-7-步离线读出电子结构)
11. [验收清单](#11-验收清单)
12. [报错对照表](#12-报错对照表)
13. [适用范围](#13-适用范围)
14. [附录：全部命令行参数](#14-附录全部命令行参数)

---

## 0. 总览

框架由三个分别训练的模型组成：

| 模型 | 输入 | 给出什么 | 训练命令 |
|---|---|---|---|
| **H0 网络** | 结构 | 中性态的哈密顿量矩阵；它的中间特征供短程头使用 | `scripts/train_h0.py` |
| **电荷锁** | 结构 + 额外电子数 | 加减电子引起的变化：能量、力、化学势、电荷分布、静电势 | `python -m ictc_volth.charge_lock.training` |
| **短程头** | 结构 + H0 特征 | 与电荷无关的短程能量和力 | `python -m ictc_volth.charge_lock.short_training` |

依赖关系：

```text
DFT（每个结构至少三个电荷态）
   │
   ├─ 中性态 H(R) ─────────→ ① H0 网络 ──特征──┐
   │                              │            │
   ├─ 各个电荷态的 E F mu 势 ─→ ② 电荷锁 ─────→ ③ 短程头 ──→ ④ 恒电势 MD ──→ ⑤ 轨迹分析
   │                              │                                          │
   └─ 中性态 INPUT ─→ 边界        └──────── 静电势 + H0 ──→ ⑥ H(n)：能带、费米能级（离线）
```

- ① 和 ② 互不依赖，可以同时训练。③ 需要 ① 和 ② 都完成。
- MD 的能量是

  ```text
  E(x, n) = E_sr(x) + [L(x, n) − L(x, 0)] + E_lr(x) + D3(x)
  ```

  `E_sr` 是短程头；`L` 是电荷锁，只取加电子后的变化；`E_lr` 是锁的中性电荷和偶极的平滑长程静电；`D3` 是解析色散：训练短程头时从标签里扣掉的那一项，MD 里自动加回，也可以用 `--dispersion` 另外指定。
- MD 里只用 H0 网络的特征，**不对角化哈密顿量**。能带是事后抽帧离线算的。

## 1. 约定：符号、单位、名词

单位：长度 Å，时间 fs，能量 eV，力 eV/Å，电荷 e，温度 K。

| 符号 | 含义 |
|---|---|
| `n`（数据里叫 `q`） | 晶胞里**多出来的电子数**。`n > 0` 得电子，`n < 0` 失电子。净电荷是 `−n` |
| `mu` | 电子化学势，相对栅极参考：`mu = E_F − V_gate`。通常是负的几个 eV |
| 电极电势 | 与 `mu` 方向相反：`mu` 降低 = 电极电势升高 = 失电子 |

- `mu` 不是相对标准氢电极的电势。两者差一个常数，要用同一套边界设置下的参考体系另行标定。
- 两次计算的 `mu` 能直接比较，前提是边界摆法相同（补偿面、偶极修正、阻挡势的位置）。

| 名词 | 说明 |
|---|---|
| 电荷锁 | 决定额外电子怎样分布、能量和化学势怎样变的模型。有两种 |
| 二次锁 | 默认模式。能量是 `n` 的二次函数，`mu` 随 `n` 线性变化。适合金属性薄膜 |
| 填充锁 | 加 `--filling`。每个原子有两条能带可以填，`mu` 可以在带隙处陡升。又称能带填充平衡（band-filling equilibration，BFE） |
| 短程头 | 短程能量模型。推荐 `--kind mace` |
| 计算设置（level） | 由 INPUT 自动识别的泛函、+U、自旋组合，见 DATA_FORMAT 2.4 节 |
| 边界（boundary） | 补偿面、偶极修正、阻挡势的位置。是输入，不是拟合参数 |

**选哪种锁**：

| 体系 | 用哪种 |
|---|---|
| 金属，或带电范围内费米能级不碰到带隙 | 二次锁或填充锁都行。二次锁更快 |
| 半导体、绝缘体、氧化物/水界面，或不确定 | 填充锁 |
| 需要模拟充放电平台 | 填充锁 |

## 2. 安装

### 2.1 硬件

- 训练和 MD 需要 NVIDIA GPU，Linux。CPU 能跑测试和小例子，速度不适合生产。
- 训练 H0 的快速算子要求 compute capability 8 或更高（A100、4090、H100 等）。

### 2.2 步骤

```bash
git clone https://github.com/Parity-LRX/ICTC-VoltH.git
```

```bash
cd ICTC-VoltH
```

先装好与 CUDA 匹配的 PyTorch，再装本库：

```bash
pip install -e '.[h0,md,pme,test]'
```

克隆下来的目录要留着：`scripts/` 里的程序从这里运行，pip 不会安装它们。

MACE 短程头需要 ICTC-O3-HP 库（Python 包名 `mace_ictc`），测试过的提交是 `3f00c6b`：

```bash
git clone https://github.com/Parity-LRX/ICTC-O3-HP.git ../ICTC-O3-HP
```

```bash
git -C ../ICTC-O3-HP checkout 3f00c6b
```

```bash
pip install -e '../ICTC-O3-HP[hp,train]'
```

| 组件 | 什么时候需要 |
|---|---|
| `ase`（`[md]`） | MD |
| `vesin[torch]` 0.6.1 以上、低于 0.7（`[pme]`） | 默认的邻居表，几乎处处要用 |
| `pyscf`、`pytest`、`scipy`（`[test]`） | 跑测试 |
| `scipy`、`triton`、`ninja`（`[h0]`） | 训练 H0；快速算子 |
| CUDA 工具包、C++ 编译器 | 快速算子，第一次使用时编译 |

要求 Python 3.10 以上、torch 2.4 以上；MACE 短程头（示例也用到）要求 torch 2.7 以上、e3nn 低于 0.6。一套测试过的版本：Python 3.11，torch 2.7.1+cu128，numpy 2.4.4，e3nn 0.5.6，opt-einsum-fx 0.1.4，ase 3.28.0，triton 3.3.1，
scipy 1.17.1，vesin 0.6.3，CUDA 工具包 12.4。

### 2.3 环境变量

推荐在作业脚本里设置：

```bash
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_HOME=/path/to/cuda-12.4 PATH=/path/to/cuda-12.4/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.0
export NVIDIA_TF32_OVERRIDE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MACE_USE_CUEQ_CG=0
export CACHE=/path/to/kernel_cache
export XDG_CACHE_HOME=$CACHE TORCH_EXTENSIONS_DIR=$CACHE/extensions TRITON_CACHE_DIR=$CACHE/triton
export FSCETP_ICTD_CACHE_DIR=$CACHE/ictd ICTD_DOUBLE_COVER_CACHE_DIR=$CACHE/ictd2 CUDA_CACHE_PATH=$CACHE/cuda
```

- `TORCH_CUDA_ARCH_LIST`：A100 用 8.0，4090 用 8.9，H100 用 9.0。
- 缓存目录存编译好的算子和系数表（`FSCETP_ICTD_CACHE_DIR` 是 `mace_ictc` 用的）。第一次启动要几分钟，之后直接复用。
- 不要打开 TF32。网络按单精度的正常舍入来验收，TF32 会把误差放大几个量级。

### 2.4 检查安装

```bash
python -c "import ictc_volth, mace_ictc.hp, vesin_torch, triton, scipy, torch; print(torch.__version__, torch.cuda.is_available())"
```

```bash
python -m pytest tests -q
```

测试在带 GPU 的节点上跑，先装好 `[test]` 里的包。缺少相应硬件或可选库时，部分测试会自动跳过。

## 3. 开跑之前

养成这几个习惯，能避免大部分返工：

1. **从代码快照跑，不从正在改的仓库跑。** 检查点里记着训练代码的指纹，代码一改，加载时要重新比对结果。

   ```bash
   mkdir -p /work/code_v1 && git archive HEAD | tar -x -C /work/code_v1
   ```

   之后设 `PYTHONPATH=/work/code_v1`，并记下 `git rev-parse HEAD`。运行前先离开仓库目录（例如 `cd /work/runs`）：
   `python -m` 和 `torchrun -m` 会优先用当前目录里的代码，站在仓库里跑，用的就不是快照。
2. **写下三件事再提交训练**：代码是哪个提交；从零训练还是接着训练；用哪份数据、多少帧。
3. **每次运行用新的输出目录。** `--out` 不要事先建，也不要把作业日志放进去：锁、短程头和 MD 只要目录已存在就报错。
4. **先小后大。** 先确认能启动、显存够、检查通过，再提交长作业。H0 和锁用 `--stop-after`；短程头用 `--epochs 1 --eval-every 1`
   和另一个 `--out`，`--h0-cache` 可以共用；MD 用很小的 `--steps`。
5. **锁和短程头是配套的。** 短程头记着它用的锁的 sha256，换了锁必须重训短程头。锁文件也不要改名后覆盖。

本手册用下面这些路径作例子：

```bash
export DATA=/work/data RUNS=/work/runs CODE=/work/code_v1 PYTHONPATH=/work/code_v1
```

`/work`、`W001`、`WSe2`、`TiO2_water` 和轨道文件 `W.orb`、`Se.orb` 都是例子，换成自己的路径、结构、材料和文件。`$RUNS` 要先建好。
在作业脚本里，先设好 2.3 节的环境变量和上面这些路径，进入 `$RUNS`，再运行命令。

## 4. 第 1 步：准备并检查数据

1. 按 [DATA_FORMAT.zh-CN.md](DATA_FORMAT.zh-CN.md) 第 2 节做 DFT，每个结构至少三个电荷态。
2. 转成第 3 到 7 节的文件。转换脚本依赖各自的 DFT 目录，仓库里不提供。
3. 运行自检，说明见 DATA_FORMAT 第 11 节：

   ```bash
   python $CODE/scripts/check_data.py --root $DATA --bands $DATA/bands --atoms $DATA/bands --orbitals W=W.orb Se=Se.orb
   ```

没有相应文件时，去掉 `--bands`、`--atoms` 或 `--orbitals`。

**通过标准**：最后一行是 `no problems found`；计算设置只有预期的那几个；该有 H0、S、能带标签的帧都数到了。
脚本不做对角化，H0 和 S 的能级与 ABACUS 相差是否在 1 meV 以内，要自己核对一次（DATA_FORMAT 第 11 节）。

## 5. 第 2 步：训练 H0

### 5.1 先试跑

```bash
python -u $CODE/scripts/train_h0.py --root $DATA --materials WSe2 \
    --stop-after 2 --out $RUNS/h0_try
```

看三点：

- 启动检查 `checks` 是否都通过。检查通过之前不写任何文件，失败时只能看屏幕输出。
- 标签超出截断时会有 `labels_cut`，写明丢掉的比例。
- 显存够不够，看 `update` 里的 `peak_GB`。`frames` 里的 `gpu_GB` 只是开训前的占用。

### 5.2 正式训练

```bash
python -u $CODE/scripts/train_h0.py --root $DATA --materials WSe2 \
    --epochs 1500 --out $RUNS/h0
```

几百帧、几百原子的大数据集，标签放内存，并把学习率调度相应缩短：

```bash
python -u $CODE/scripts/train_h0.py --root $DATA --materials TiO2_water \
    --epochs 500 --plateau-updates 10000 4000 1000 --warmup-epochs 2.5 --score-every 5 \
    --labels-in memory --out $RUNS/h0
```

- 每次更新用一帧，所以一个 epoch 的更新次数等于训练帧数。总更新次数在 10 万到 20 万之间比较合适，按帧数反推 `--epochs`。
- H0 训练只支持单进程单卡。
- `--materials` 可以写多个，**用空格分隔**（锁和短程头的同名参数用逗号分隔），前提是每种元素只有一套轨道。带 SOC 和不带 SOC 的帧不能混，用 `--soc yes` 或 `--soc no` 选一种。

### 5.3 重要参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--cutoff` | 8 Å | H0 的截断，约为两个最大轨道半径之和。半径 8 bohr 的轨道取 8 Å，10 bohr 取 10.6 Å。标签必须覆盖到这里，更远的矩阵元不计 |
| `--epochs` | 1000 | 见上 |
| `--peak-lr` | 2e-3 2e-3 | 主干和读出头的峰值学习率 |
| `--schedule` | plateau | 平滑后的验证误差停止下降就减半 |
| `--patience` / `--cooldown` / `--ema` | 100 / 40 / 0.1 | plateau 规则的等待时间、降后冷却期和平滑系数，单位是 epoch |
| `--plateau-updates` | 关 | 同样三个量改用更新步数给出（`10000 4000 1000`），代替上一行的选项。帧数多时用它，因为那时一个 epoch 就有很多步 |
| `--factor` | 0.5 | 每次降到原来的几倍。0.7 更温和 |
| `--blocks` | 8192 | 每次更新抽多少个壳层块，也可以写成占每帧总块数的比例（`0.04` 即 4%，至少 8192）。抽样是加权的，平均等于全矩阵损失 |
| `--labels-in` | gpu | 显存放不下标签时用 `memory`，结果相同 |
| `--holdout` | 验证划分 | 留出评估的帧 |

其余参数保持默认。`--norm shared`、`--node-fade 0.8`、`--whole-grids` 这三项保证原子靠近、离开时特征平滑变化，
是 MD 稳定的前提，不要关。

基组里有 f 轨道时，原子自身的块需要五阶和六阶的角动量分量，主干的最高阶数是默认的 4 时，网络的自环边传不了。`--onsite-sums` 默认打开，用邻居求和给出这几阶。
主干是 4 阶、又没有 f 轨道时，不加任何东西。不带它训练的旧检查点照常可用，续跑时沿用检查点自己的设置。

内存估算：每个有向原子对的标签占 `4w²` 字节（无 SOC）或 `32w²` 字节（有 SOC），`w` 对所有原子相同：
每个 l（0 到 3）取各元素里最多的壳层数，至少 1，乘 2l+1 再相加。`w = 27` 时分别约 3 kB 和 23 kB。

### 5.4 输出

| 文件 | 内容 |
|---|---|
| `last.pt` | 最近一次评估时的完整状态，用于续跑 |
| `best.pt` | 验证误差最低的模型（没有留出帧时按训练误差），**给短程头用这个** |
| `final.pt` | 训练结束时的模型。被 `--stop-after` 提前停下的运行不写它 |
| `manifest.json` | 数据、网络、代码的完整记录 |
| `log.jsonl` | 每行一个事件：`checks`、`frames`、`score`、`epoch`、`update` 等 |

看进度：

```bash
grep '"score"' $RUNS/h0/log.jsonl | tail -3
```

### 5.5 续跑

命令和参数完全不变，加上 `--resume`：

```bash
python -u $CODE/scripts/train_h0.py --root $DATA --materials WSe2 \
    --epochs 1500 --resume $RUNS/h0/last.pt --out $RUNS/h0
```

默认的 plateau 调度可以在续跑时把 `--epochs` 改大，接着往后训。`--labels-in`、`--stop-after`、`--check-frames` 也可以变。
其他参数、代码快照、torch 和 numpy 的版本都必须和原来一样，否则会被拒绝。异常中断后续跑，`log.jsonl` 里会有重复的事件。

### 5.6 怎么判断好坏

- 验证集矩阵元误差（均方根）几 meV 是正常水平。
- 矩阵元误差小不等于能带准。要做离线电子结构的话，抽几帧验证结构，用预测的 H0 和 DFT 的 S 对角化，和 DFT 能带比。
  `scripts/predict_h0.py` 给出一帧的预测和它与标签的差，用法见第 10 节。

## 6. 第 3 步：训练电荷锁

锁与 H0 无关，只用各电荷态的标签。

### 6.1 填充锁

```bash
torchrun --standalone --nproc_per_node=4 -m -- ictc_volth.charge_lock.training \
    --root $DATA --out $RUNS/lock \
    --filling --bands $DATA/bands --atoms $DATA/bands \
    --batch 4 --lr 2e-3 --epochs 300 --eval-every 10
```

- 保留 `-m --` 里的 `--`：省掉时，`--start` 这样的参数会被 torchrun 当成自己的。没有 `torchrun` 命令时用 `python -m torch.distributed.run`。
- 多个进程可以共用一张卡，可以先从每张卡 3 到 4 个进程试起。`--nproc_per_node` 是总进程数，不要超过 `--batch`，
  多出来的进程没有活干。除舍入误差外，结果与单进程一致。
- 单进程直接 `python -m ictc_volth.charge_lock.training …`。
- 从零训练即可，不需要先训练二次锁。
- 没有能带标签就去掉 `--bands` 和 `--atoms`。带隙体系这时要用 `--gap-start <带隙 eV>` 给一个起点。
  从零带隙开始，网络可能把中性膜的静态偶极误学成原子间的电子转移。

### 6.2 二次锁

```bash
python -m ictc_volth.charge_lock.training --root $DATA --out $RUNS/lock_q --epochs 300
```

### 6.3 重要参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--materials` | 全部 | 只用这些材料，逗号分隔 |
| `--mirror` | 无 | INPUT 不在原路径时，到 `<目录>/<ID>/INPUT` 找 |
| `--batch`、`--lr`、`--epochs` | 8、1e-3、300 | 填充锁建议 4、2e-3、300，要自己写上 |
| `--rc` | 6 Å | 网络截断。真空必须比它厚 |
| `--loss-weights` | 见附录 | 只写要改的项，如 `dF=300` |
| `--lr-bands` | 3e-3 | 填充锁能带参数的学习率 |
| `--low-smear` | 0.025 eV | 低温能带标签对应的电子温度 |
| `--start <二次锁>` | 无 | 从训练好的二次锁出发。一般不需要 |

### 6.4 输出

| 文件 | 内容 |
|---|---|
| `last.pt` | 最近一次评估的 epoch。**训完后就是最后一个，用它** |
| `best.pt` | 评估过的 epoch 里验证损失最低的。填充锁只算前 `--fill-ramp` 次更新之后的 |
| `config.json` | 参数、网络设置、边界、训练和验证的帧 |
| `log.jsonl` | 每个 epoch 一行；评估的 epoch 带各材料的验证误差 |

学习率末段降到很低，`last.pt` 和 `best.pt` 差别通常很小。

### 6.5 续跑

参数完全相同，加 `--resume`，`--out` 也不变：

```bash
torchrun --standalone --nproc_per_node=4 -m -- ictc_volth.charge_lock.training \
    --root $DATA --out $RUNS/lock \
    --filling --bands $DATA/bands --atoms $DATA/bands \
    --batch 4 --lr 2e-3 --epochs 300 --eval-every 10 --resume $RUNS/lock/last.pt
```

进程数可以变。`--epochs` 不能靠续跑加长，要从头就定好。

有时间限制的队列可以加 `--stop-after 50`，每次跑 50 个 epoch 就存盘退出。

### 6.6 看哪些数

验证误差在 `log.jsonl` 里评估过的 epoch 的 `validation` 下面，按"材料/计算设置"分组。`all` 只有帧数和平均损失：

| 键 | 含义 |
|---|---|
| `mu_rmse_meV` | 化学势误差 |
| `dF_rmse_meVA` | 带电引起的力变化的误差 |
| `plane_rmse_meV`、`cube_rmse_meV` | 静电势响应的误差，按每个额外电子算 |

`train_eval` 是训练帧的同一组误差；`train_rmse_meV` 是这个 epoch 边更新边统计的，和 `validation` 比较时要用 `train_eval`。画训练曲线：

```python
import json
rows = [json.loads(line) for line in open("/work/runs/lock/log.jsonl")]
rows = [r for r in rows if r.get("validation")]
group = next(g for g in rows[0]["validation"] if g != "all" and g in rows[0]["train_eval"])      # 例如 "WSe2/default"
epoch = [r["epoch"] for r in rows]
mu_validation = [r["validation"][group]["mu_rmse_meV"] for r in rows]
mu_training = [r["train_eval"][group]["mu_rmse_meV"] for r in rows]
```

极性界面的 `mu` 误差可能大部分来自不同膜之间的整体平移，即每张膜的水层偶极不同；同一张膜上电势随电荷的变化要准得多。
只在训练结束后下结论：训练早期，填充锁可能在中性膜里给出假的电荷转移。

## 7. 第 4 步：训练短程头

推荐用读 H0 特征的 MACE 头：

```bash
python -m ictc_volth.charge_lock.short_training --root $DATA --lock $RUNS/lock/last.pt \
    --h0 $RUNS/h0/best.pt --h0-package ictc_volth \
    --kind mace --h0-rank 16 --h0-width 4 --h0-lmax 3 --h0-whiten no --h0-gate yes \
    --h0-cache $RUNS/h0_cache \
    --F 64 --layers 2 --rc 6 --mace-lmax 3 --mace-edge-lmax 3 --mace-correlation 3 \
    --epochs 1000 --batch 4 --lr 2e-3 --weights E=10,F=100 --eval-every 50 --seed 1 \
    --out $RUNS/short
```

**没有续跑功能，只支持单进程单卡。** 时间要一次给够。

程序先做一遍准备：算每帧的锁参考能、算 H0 特征和它对坐标的导数、做一致性检查，然后才开始训练。
H0 特征存在 `--h0-cache`，下次同样的 H0、同样的数据直接用。缓存可能有很多 GB。

### 7.1 重要参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--kind` | `moments` | 推荐 `mace`。其他几种见附录 |
| `--h0` | 无 | H0 检查点。不给的话，`--kind mace` 就是普通 MACE，不读 H0 |
| `--h0-package` | `ictc_volth` | H0 网络的代码包名 |
| `--h0-rank`、`--h0-width` | 256、16 | 默认值是给别的头用的。MACE 头用 16 和 4，读多了缓存大，也可能过拟合 |
| `--h0-whiten` | yes | MACE 头用 `no` |
| `--h0-gate` | no | **用 `yes`**：原子离开后能量平滑回到常数，避免拉开时力乱跳 |
| `--F` | 32 | 每个角动量的通道数，用 64 |
| `--smooth` | `rc/2` | 从标签里扣掉的长程静电的平滑宽度，保持默认 |
| `--weights` | E=1,F=100 | 能量、力的损失权重。构型差别大的数据用 E=10 |
| `--clip` | 2.5 | 梯度裁剪。整体放大权重时要同比放大 |
| `--states` | mean | 标签是 DFT 的能量和力扣掉锁和色散之后的部分，对该结构的各电荷态取平均；`neutral` 只用中性态 |
| `--h0-jac-host` | 关 | 显存不够时把 H0 导数放内存 |

### 7.2 输出

| 文件 | 内容 |
|---|---|
| `best.pt` | 最后十分之一 epoch 里、评估过的当中验证损失最低的（没有验证集时按训练损失），**MD 用这个** |
| `last.pt` | 最后一个 epoch |
| `config.json`、`log.jsonl` | 参数和参考能；训练记录 |
| `frames.json` | 最后一个 epoch 时验证帧和 `--holdout` 帧各自的误差 |

日志里 `total_*` 是**整个模型**（锁 + 短程头 + 色散）对 DFT 的误差，看它；`E_rmse_meV_atom`、`F_rmse_meVA` 是短程头对自己标签的误差。

## 8. 第 5 步：分子动力学

### 8.1 准备初始结构和边界

`init.npz` 要有 `x`、`c`、`Z`，见 DATA_FORMAT 第 9 节。最省事的办法是从数据集里取一帧：

```python
import json
import numpy as np
from ictc_volth.charge_lock import dft_labels as dd

s = dd.load_sample("/work/data", "W001")
np.savez("init.npz", x=s["x"], c=s["c"], Z=s["Z"])
json.dump(s["boundary"], open("boundary.json", "w"))
```

- 自己搭的结构，c 方向的长度、膜的高度、边界元件的位置要与训练数据一致。面内可以扩胞，写法见下。
- 电子数、电荷范围、电阻都是**每个晶胞**的量。面积扩大 k 倍，同样的状态对应 k 倍的 `--n`，电阻 `--resistance-ohm` 除以 k。
- **不要从完美晶体出发。** 对称性会让 H0 的一部分特征恰好为零，归一化会放大舍入误差。给每个原子加约 0.01 Å 以上的随机位移，
  或者用 MD 抽出的帧。
- 层状材料的层间距从接近平衡的值开始，压得太近会弹开。

2 × 2 扩胞并加随机位移：

```python
a, b = s["c"][0], s["c"][1]
x = np.concatenate([s["x"] + i * a + j * b for i in range(2) for j in range(2)])
x = x + np.random.default_rng(0).normal(0, 0.02, x.shape)
c = s["c"] * np.array([[2.0], [2.0], [1.0]])
np.savez("init_2x2.npz", x=x, c=c, Z=np.tile(s["Z"], 4))        # 边界文件不变
```

这一帧的电荷，按每单位面积算。训练数据覆盖的范围要看全部训练帧：

```python
area = np.linalg.norm(np.cross(s["c"][0], s["c"][1]))           # Å²
print(s["q"] / area * 100)                                      # 每 100 Å² 的电子数，和 MD 的 100 n / 面积比较
```

### 8.2 平衡

中性或固定电势下，用 Langevin 热浴平衡 1 到 2 ps：

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init init.npz --boundary boundary.json --n 0 \
    --dt 0.5 --steps 4000 --T0 300 \
    --thermostat langevin --temperature 300 --friction 0.01 \
    --every 10 --out $RUNS/md_eq
```

`--mu`、`--n`、`--source` 三选一，分别是恒电势、恒电荷、通过电阻接电源。

含氢体系 `--dt 0.5`，重元素体系可以用 1。

### 8.3 恒电势

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init $RUNS/md_eq/state.npz --boundary boundary.json --mu=-4.5 \
    --dt 0.5 --steps 20000 --fix-com --every 10 --out $RUNS/md_mu
```

- 负数写成 `--mu=-4.5`，中间用等号。用空格隔开时，`-4.`、`-1e-3` 这类写法会被当成另一个选项。
- 不加热浴就是 NVE，适合检查能量守恒。长时间采样加 `--thermostat langevin --temperature 300 --friction 0.002`。
- 带电的膜会受到补偿面的净吸引力 `n²e²/(2ε₀A)`，时间长了整体向补偿面漂移。`--fix-com` 固定质心，带电的长轨迹都应加上。
- 电势取多少：先用 `--n 0` 跑一小段，读 `trace.jsonl` 里的 `mu`，这就是零电荷时的化学势；再在它两侧取值，
  并先短跑一段，确认每单位面积的 `n` 没有超出训练数据的范围。有带隙时，在价带顶到导带底之间改变 `mu`，电荷几乎不变。
  下面例子里的电势只适用于某一个体系，要换成自己的。

### 8.4 电势或电荷随时间变化

`--mu`、`--n`、`--source` 都接受下面的写法。时间单位 fs，是绝对时间；`--t0` 只决定第一步是什么时刻：

| 写法 | 含义 |
|---|---|
| `-4.5` 或 `const:-4.5` | 常数 |
| `linear:0=-4.75,5000=-2.2,15000=-7.3` | 折线，端点外保持不变 |
| `linear:0=-2.2,10000=-2.2,10000=-4.75` | 同一时刻写两次表示跳变，时刻要正好落在某一步上 |
| `triangle:-4.75,-2.2,20000` | 在两值之间往复，周期 20 ps |
| `sine:-4.5,0.2,1000` | 中心值、振幅、周期 |

循环伏安式扫描：

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init $RUNS/md_eq/state.npz --boundary boundary.json \
    --mu "linear:0=-4.75,5000=-2.2,15000=-7.3,20000=-4.75" --t0 0 \
    --dt 0.5 --steps 40000 --fix-com --every 5 --out $RUNS/md_sweep
```

从 `state.npz` 开始时，时间默认接着上一段走。新的电势程序想从 0 开始计时，就加 `--t0 0`。

### 8.5 经过电阻充电、放电

电极不是瞬间充满的。`--source` 给出电源的化学势，电流由电阻决定：`dn/dt = (mu_source − mu) / R`，其中 R 的单位是 eV·fs/e²（1 Ω = 1.602 × 10⁻⁴ eV·fs/e²；命令行里填的是 Ω）。

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init $RUNS/md_eq/state.npz --boundary boundary.json \
    --source "linear:0=-2.2,10000=-2.2,10000=-4.75" --t0 0 --n0 0 --resistance-ohm 7e7 \
    --dt 0.5 --steps 40000 --fix-com --every 1 --out $RUNS/md_rc
```

- `--every 1` 是为了事后能核对电路方程（9.1 节），间隔大了核对不了。
- `--resistance-ohm` 是**每个晶胞**的电阻。面电阻为 r（Ω·m²）、晶胞面积为 A（Å²）时，R = r / (A · 10⁻²⁰) Ω。
- 也可以用 `--rc-time <fs>` 直接给时间常数，程序按起点的电容换算成电阻。起点在带隙里，电容几乎为零，这时会报错，请改用 `--resistance-ohm`。
- 时间常数要远大于步长 `--dt`。要不要比离子运动更慢，看想研究什么。
- 恒电流充电：`--n "linear:0=0,10000=0.2"` 在 10 ps 内匀速加 0.2 个电子，之后保持不变。

### 8.6 续跑

把上一段的 `state.npz` 当 `--init`，换新的 `--out`，其他参数重写一遍，但**不要给 `--T0`、`--t0`、`--n0`**（`--n0` 只用于 `--source`）：

```bash
python -m ictc_volth.charge_lock.md --lock $RUNS/lock/last.pt --short $RUNS/short/best.pt \
    --init $RUNS/md_mu/state.npz --boundary boundary.json --mu=-4.5 \
    --dt 0.5 --steps 20000 --fix-com --every 10 --out $RUNS/md_mu_2
```

时间、能量积分、热浴的随机数、电路的电荷和电阻都会接上。`--steps` 是这一段的步数。换了模式（`--mu`、`--n`、`--source`）或色散，能量积分重新开始。
续跑时如果照抄了 `--t0 0 --n0 0`，电势程序会从头再来，电荷被放回 0，而且不报错。

### 8.7 保护措施

默认只在算不下去时停：出现非有限值、原子进入边界元件、真空太薄、求解失败。想按温度、力等提前停，可以加：

```text
--max-T 2000  --max-force 50  --max-abs-n 1.0  --min-distance 0.6  --max-residual 1e-3
```

数值按体系选。含水体系 O–H 键长约 0.97 Å，`--min-distance` 要小于它。

### 8.8 输出

| 文件 | 内容 |
|---|---|
| `config.json` | 全部参数、原子数、元素 |
| `trace.jsonl` | 每 `--every` 步一行，见下表 |
| `frames.f64` | 每 `--every` 步一帧：坐标、速度、力 |
| `state.npz` | 最后的状态，用于续跑 |
| `end.json` | 是否正常结束、停止原因、各量的极值 |

`trace.jsonl` 的主要字段：

| 字段 | 含义 |
|---|---|
| `t_fs`、`T` | 时间、温度 |
| `mu`、`n` | 化学势、额外电子数 |
| `U`、`K`、`H` | 势能（恒电势时是巨势 `E − mu·n`）、动能、守恒量（已计入电源做的功、热浴和电阻的热） |
| `drift_meV_atom` | 守恒量偏离起点多少，meV/原子 |
| `C` | 电容 dn/dμ，e/eV。只有填充锁的电路模式有值，填充锁的其他模式是 `null` |
| `a`、`m`、`k` | 二次锁的系数，电容是 `1/k` |
| `mu_source`、`current_e_per_fs`、`joule` | 电源化学势、电流、焦耳热（电路模式） |
| `maxF`、`min_A` | 最大力、最短原子间距 |
| `com` | 质心位置 |
| `ms` | 每步用时，毫秒 |

读轨迹：

```python
import json
import numpy as np

run = "/work/runs/md_mu"
cfg = json.load(open(f"{run}/config.json"))
frames = np.fromfile(f"{run}/frames.f64", dtype="<f8").reshape(-1, cfg["N"], 9)
x, v, F = frames[..., :3], frames[..., 3:6], frames[..., 6:]
trace = [json.loads(line) for line in open(f"{run}/trace.jsonl")]
```

转成 ASE 能读的文件：

```python
from ase import Atoms
from ase.io import write

d = np.load(f"{run}/state.npz")
write("traj.xyz", [Atoms(numbers=d["Z"], positions=p, cell=d["c"], pbc=(True, True, False)) for p in x])
```

这个文件里只有坐标、元素和晶胞，速度和力用上面的 `v` 和 `F`。

第一条记录是起点的状态。正常结束时最后一步也会记录，即使不是 `--every` 的倍数。

退出码：0 正常跑完；3 中途停止，原因在 `end.json` 的 `flags` 里；1 启动时被拒绝；2 命令行写错。

## 9. 第 6 步：检查和分析轨迹

### 9.1 自动报告

```bash
python $CODE/scripts/md_report.py runs $RUNS/md_mu
```

判据：正常结束；守恒量漂移不超过 1 meV/原子，趋势不超过 0.05 meV/原子/ps；平均温度在初始值的 1/3 到 2 倍之间；
最短原子间距不小于起点的 0.75 倍。层状材料可以同时检查层间隙：起点最大的那个间隙不能小于起点的 0.8 倍。
`--layer-atoms` 是每个**原子层**的原子数，各层必须相同：

```bash
python $CODE/scripts/md_report.py runs --layer-atoms 25 $RUNS/md_mu
```

判据是为 NVE 设计的。带热浴的轨迹主要看温度、最短间距和结构是否合理。

电压跳变经过电阻的轨迹：

```bash
python $CODE/scripts/md_report.py circuit $RUNS/md_rc
```

它检查电荷是否按电路方程弛豫，只支持有一次跳变、而且用 `--every 1` 记录的轨迹。不要只看退出码，看输出里的几项：
填充锁要求 `equation_holds` 和 `weights_as_decided` 都是 `true`；二次锁看 `R_fit_over_R` 是否接近 1。

### 9.2 常用分析

- **电容**：由平均电荷 `n(mu)` 的斜率得到。恒电势下 `n` 的涨落只来自离子运动，单用它得不到全部电容。填充锁的电路轨迹可以直接读 `trace.jsonl` 的 `C`，二次锁用 `1/k`。
- **充电平台**：对变电势轨迹画 `n` 对 `mu`。带隙内 `n` 几乎不变，即平台。它的宽度跟着带隙走，展宽会让它变窄一些。
- **电荷在哪里**：锁给出每个原子的电荷变化。10.3 节的代码里，`state["Y"][1, 0] - state["Y"][0, 0]`
  就是每个原子多出的电子数，合计等于 `n`，正值表示得电子。

### 9.3 抽帧做 DFT 复核

发表或下结论之前，从轨迹里抽 10 到 20 帧做同样设置的 DFT 单点，比较力、`mu`，并看误差是否随时间增大。
误差明显高于验证集，说明轨迹走到了训练数据没有覆盖的区域，把这些帧加进数据重新训练。

## 10. 第 7 步：离线读出电子结构

带电结构的哈密顿量由中性哈密顿量加上锁的静电势得到：

```text
H(n)_ab = H0_ab + ½ (V_A + V_B) S_ab
```

`V_A` 是额外电子在原子 A 处造成的势能变化，对锁给该原子的高斯分布取平均，以栅极为参考。不需要另外训练。

### 10.1 数据集里的结构

用 DFT 的 H0 和 S（`operators8/<ID>.npz` 里要有 `S`）。边界、电子数（`nelec`）和展宽都取自数据，
所以这个结构必须是完整的样本，INPUT 也要在。数据不是费米-狄拉克展宽时，加 `--smearing`。
`--electrons` 和 `--smearing` 会替换数据里的值，这时不再打印 DFT 的 `mu` 作对照。只用来训练 H0 的数据，用 10.2 节的写法：

```bash
python $CODE/scripts/charged_bands.py --lock $RUNS/lock/last.pt --root $DATA --id W001 --n 0.15 --out $RUNS/bands.npz
```

改用网络预测的 H0：

```bash
python $CODE/scripts/predict_h0.py --h0 $RUNS/h0/best.pt --root $DATA --id W001 --out $RUNS/h0_W001.npz
```

```bash
python $CODE/scripts/charged_bands.py --lock $RUNS/lock/last.pt --root $DATA --id W001 \
    --operators $RUNS/h0_W001.npz --n 0.15
```

`predict_h0.py` 会打印预测与标签的最大误差和均方根误差，以及文件里有没有 S。标签里没有 S 时，像下面那样加 `--orbitals`；
这时打印的 `S_beyond_cutoff` 是因为超出网络截断而没有计入的 S 矩阵元的最大值。

### 10.2 MD 轨迹里的帧

没有 DFT，S 由 ABACUS 轨道文件直接算（和训练数据用的是同一套文件）：

```bash
python $CODE/scripts/predict_h0.py --h0 $RUNS/h0/best.pt --structure $RUNS/md_mu/state.npz \
    --orbitals W=W.orb Se=Se.orb --out $RUNS/h0_md.npz
```

```bash
N=$(python -c "import numpy as np; print(float(np.load('$RUNS/md_mu/state.npz')['n']))")
python $CODE/scripts/charged_bands.py --lock $RUNS/lock/last.pt --operators $RUNS/h0_md.npz \
    --boundary boundary.json --electrons 1150 --n=$N --out $RUNS/bands_md.npz
```

- `--structure` 是带 `x`、`c`、`Z` 的 npz。轨迹中间的一帧，用 8.8 节的办法读出坐标再存成这个格式。
- `--electrons` 是中性晶胞的价电子总数，`--n` 是这一帧的额外电子数：`state.npz` 里的 `n`，或者 `trace.jsonl` 里与这一帧对应的那条记录的 `n`。
  1150 只是例子。
- 锁学过几种计算设置时要给 `--level`；二次锁要给 `--smearing`（eV）。MD 用过别的 `--smearing` 时，这里给同一个值。
- `--cutoff`（Å）只规定多远以内的原子对必须都在文件里，默认按文件里写的，没写按 8。存下的原子对全部参与计算。
- `--mesh 6 6` 加密 k 网格。结果的 npz 里有 `k`、`neutral`、`charged`（k 点 × 能级，eV，零点与 H0 相同）、每个原子的 `potential`、
  `fermi`（中性、带电）。
- `--kpoints 文件` 另外算一串 k 点的能级，用来画能带图：每行一个点，以倒格矢为单位。结果存为 `path`、`path_neutral`、`path_charged`，所以要同时给 `--out`。

### 10.3 在自己的脚本里用

```python
import sys

import numpy as np
import torch
from ictc_volth.charge_lock.boundary import Boundary
from ictc_volth.charge_lock.h_response import charged_hamiltonian, state_potential
from ictc_volth.charge_lock.lock import load_lock

sys.path.insert(0, "/work/code_v1/scripts")
from charged_bands import at_k, blocks, levels

h = dict(np.load("/work/runs/h0_md.npz"))                 # predict_h0.py 写出的文件
n = 0.1                                                   # 额外电子数
lock, _ = load_lock("/work/runs/lock/last.pt", "cuda")
f64 = lambda v: torch.as_tensor(v, dtype=torch.float64, device="cuda")
frame = lock.double().frame(f64(h["x"]), f64(h["c"]), torch.as_tensor(h["Z"], device="cuda"), Boundary.load("boundary.json"), tol=1e-10)
state = frame.states(nx=[0., n], tol=1e-9)
V = state_potential(frame, state["Y"], state["Y"][:1])[1].detach()       # 每个原子一个值，eV

widths = h["widths"] * int(h["spin"])                     # 每个原子的自旋轨道数
atom = torch.as_tensor(np.repeat(np.arange(len(widths)), widths), device="cuda")
k = (0., 0., 0.)
H0k, Sk = (torch.as_tensor(m, device="cuda") for m in at_k(blocks(h), widths, k))
bands = levels(charged_hamiltonian(H0k, Sk, V, 1., atom), Sk, k)         # eV
```

- `V` 已经是加 `n` 个电子后的全部势能变化，所以 `charged_hamiltonian` 里的倍数是 1。
- 锁学过几种计算设置时，`frame` 要另给 `level=`（`theory.level_index`）。电子温度与标签不同时，填充锁可以给 `smear=`（eV）。
- 求费米能级时，把 `N0 + n` 个电子按 k 权重和展宽填进全部 k 点的能级，每个能级 2 个，有 SOC 时 1 个。

### 10.4 注意

- **零点**。DATA_FORMAT 第 6 节第一种零点（对齐到栅极）的 H0，包括这样训练出来的网络，费米能级直接和 `mu(n)` 比较。
  如果用的是 ABACUS 原始的 H，要先减去 `V_gate · S`。
- 训练 H0 时从标签里扣掉了阻挡势和平滑静电势的（第二种零点），读能带前要加回 `B + ½(φ_i + φ_j)·S`。`B` 和 `φ_i` 由做标签时用的
  DFT 静电势得到，仓库里不提供这一步。所以这类体系目前能直接读出的是做过 DFT 单点的帧。
- 自检：`charged_bands.py` 打印的 `H(n)` 费米能级与锁的 `mu(n)` 应当接近。这是一个独立的检查，不要用平移把它凑平。
- 从 H(n) 读能带和费米能级。原子电荷用锁自己的，不要用 H(n) 的 Mulliken 布居。
- 用预测的 H0 时，超出网络截断的原子对，H0 和 S 里都不计；截断按 5.3 节选取时，这些矩阵元很小。用数据里的文件时，存下的原子对全部计入。
- 不同机器上重建的基会不同（线性代数库的差异），程序会拒绝并说明。换到训练 H0 时的机型上跑。

## 11. 验收清单

| 步骤 | 通过标准 |
|---|---|
| 数据 | 自检无错误；计算设置符合预期；H0 与 S 的能级和 ABACUS 相差 1 meV 以内 |
| H0 | 启动检查全部通过；验证误差已走平 |
| 锁 | 训满全部 epoch；`mu` 误差可以接受；训练误差和验证误差没有明显分叉 |
| 短程头 | 启动检查全部通过；`total_*` 的验证误差可以接受 |
| MD，NVE | 漂移不超过 1 meV/原子；没有原子撞在一起或飞出 |
| MD，恒电势 | `mu` 等于设定值；`n` 按每单位面积算，在训练覆盖的范围内 |
| MD，电路 | 填充锁：`md_report.py circuit` 的 `equation_holds`、`weights_as_decided` 都是 `true`；二次锁：`R_fit_over_R` 接近 1 |
| 抽帧复核 | DFT 单点的误差与验证集相当 |

## 12. 报错对照表

### 数据

| 报错里的关键词 | 原因 | 办法 |
|---|---|---|
| `needed: rising, one of them zero, at least one below it and one above` | 缺电荷态，或顺序不对 | 补齐，按 `q` 从小到大排 |
| `E has the shape ..., needed ...`（或别的数组） | 数组没有与电荷态、原子或倒格矢逐项对应 | 形状按 DATA_FORMAT 第 5 节 |
| `k has no reciprocal vector with a part in the plane` | 晶胞太小，`\|G\|` 上限以内没有面内分量 | 生成 `cube` 和 `k` 时把上限调大 |
| `AssertionError`，后面是 ID 和一个数字（第几个电荷态，从 0 数起） | `mu` 与 `plane`、边界对不上 | 用 `boundary.gate_reference` 重算；检查 cube 的单位 |
| `AssertionError`，没有别的内容 | `id` 与文件名不同，或 `natoms` 与 `Z` 的个数不同 | 改 `tables/detail` 里的 json |
| `in the table, lspinorb` | 元数据和 INPUT 不一致 | 改元数据 |
| `of the dipole layer, a sheet or a barrier` | 膜离边界元件太近 | 移动膜或边界元件，重做 DFT |
| `the c axis must be normal to the slab plane` | 晶胞不是 `c = (0, 0, c_z)` | 转换晶胞 |
| `is not longer than the network cutoff` | 真空太薄，或膜跨过晶胞边界 | 平移膜使它连续；真空不够就减小截断或重做 |
| `needs labels with Fermi-Dirac occupations` | 填充锁要求费米-狄拉克展宽 | 用 `fd` 重做 DFT，或改用二次锁 |
| `labels at several electronic temperatures` | 同一计算设置里展宽不一 | 统一展宽 |
| `bands: k weights that sum to 1` | 能带文件的权重或能级数不对 | 检查 `_k6.npz` |
| `other atoms than the sample's` | 能带文件与结构不对应 | 检查 `_a6.npz` 的 `Z` |
| `do not follow the charge states` | `nelec` 与 `q` 不一致 | 令 `nelec = N0 + q` |

### H0 训练

| 报错里的关键词 | 原因 | 办法 |
|---|---|---|
| `the labels' pairs are not the pairs within` | 原子对不齐，或 `shift` 不是按 `x` 算的 | 重新生成 `operators8` |
| `H(j, i, -R)^H differs from H(i, j, R)` | 平移符号、转置或共轭弄错 | 检查转换脚本 |
| `has two basis sets` | 同一元素有两套轨道 | 统一轨道文件，或分开训练 |
| `orbitals not in the order` | 轨道没按 l、zeta、m 排 | 按 ABACUS 顺序重排 |
| `is a 'test' frame: sealed` | 指定了测试集的帧 | 换帧 |
| `frames with and without SOC` | 两种混在一起 | 加 `--soc yes` 或 `--soc no` |
| `the prediction does not transform as the labels do` | 网络代码或算子有问题；或者是一两个原子的完全对称晶胞 | 先用 `--plain` 试；换有微小位移的帧 |
| 没有报错，但误差降不下来 | 标签的轨道顺序、符号或自旋排列不对。启动检查查不出来 | 按 DATA_FORMAT 第 11 节的第 1、2 项核对 |
| `passes only with its atoms moved` | 该帧完全对称，舍入误差被放大 | `--check-frames` 给全部帧数，这样的帧会自动剔除；或换成有微小位移的结构 |
| `is of another run` | 续跑时参数变了 | 用原来的参数，或开新的运行 |
| 显存不足 | 标签太大 | `--labels-in memory`，并增加作业内存 |

### 锁和短程头

| 报错里的关键词 | 原因 | 办法 |
|---|---|---|
| `the default cell list needs vesin-torch 0.6` | 没装 vesin | `pip install 'vesin[torch]>=0.6.1,<0.7'` |
| `short-range kind 'mace' needs the ICTC-O3-HP package` | 没装 `mace_ictc` | 见 2.2 节 |
| `--resume must be a checkpoint inside --out` | 续跑目录不对 | `--out` 用原目录 |
| `--resume: arguments` | 续跑时参数变了 | 用原来的参数 |
| `--resume: the frames' charge states differ` | 数据里增加或改动了电荷态。更早的检查点没有记录电荷，只有每帧都是三个电荷态时才能续跑 | 从头训练 |
| `is none of the model's` | 锁没见过这种计算设置 | 训练短程头时用 `--levels` 筛选，或重训锁 |
| `labels at an electronic temperature of` | 与锁的电子温度不同 | 统一数据 |
| `rebuilt H0 bases differ from the reference`、`the angular bases built on this machine differ` | 线性代数库不同 | 在训练 H0 的那类机器上跑 |
| `the sign convention of its ABACUS orbitals` | 轨道符号约定不同的旧 H0 | 重训 H0 |
| `and it has no reference results to compare` | H0 的代码版本与训练时不同 | 用训练时的代码快照；或用旧代码补上参考结果，用法见 `python -m ictc_volth.charge_lock.h0_reference --help` |
| `the head's training labels had several dispersions` | 训练数据的色散参数不止一种 | 用 `--dispersion` 指定 |
| `is not positive definite`（`charged_bands.py`） | S 缺块或错位 | 重新生成文件；预测的 H0 要用训练数据那一套轨道文件 |
| `PcgError`、`FillingError` | 求解不收敛 | 多半是结构异常，先看结构；训练时也可放宽 `--cg-tol` |

### MD

| 报错里的关键词 | 原因 | 办法 |
|---|---|---|
| `the short-range model was trained against another charge lock` | 锁和短程头不配套 | 用训练短程头时的那个锁文件 |
| `were not in the training set` | 有没训练过的元素 | 补数据重训 |
| `--init has no velocities: give --T0` | 初始文件没有速度 | 加 `--T0` |
| `--T0 with a state.npz` | 续跑时又给了 `--T0` | 去掉 `--T0` |
| `the level lies in a gap` | 起点电容几乎为零 | 改用 `--resistance-ohm` |
| `--level: one of` | 模型有几种计算设置 | 用 `--level` 指定 |
| `FileExistsError` | 输出目录已存在 | 换新目录 |
| `argument --mu: expected one argument` | `-4.`、`-1e-3` 这类负数被当成选项 | 写成 `--mu=-4.5` |
| `end.json` 的 `flags` 里有求解错误 | 单精度失败后已自动改用双精度，仍不收敛 | 先看结构；二次锁可放宽 `--cg-tol`，填充锁放宽 `--fill-tol` |

### 轨迹不正常时按这个顺序查

1. 初始结构：最短原子间距、层间距是否合理；是不是完美晶体。
2. 步长：含氢体系用 0.5 fs。
3. 先跑 `--n 0` 的 NVE。中性就不稳，查结构、步长和短程头；只有带电才不稳，查电荷范围和锁。
4. 看出问题前几十步的 `maxF` 和 `min_A`，找到是哪几个原子，对照训练数据里有没有类似的环境。
5. 把出问题之前的帧拿去做 DFT，加进训练集。

## 13. 适用范围

- **体系**：法向沿 c 的薄膜，两个面内方向周期。没有体相和孤立分子的恒电势模式。
- **元素**：到 100 号，轨道到 f。模型只认训练集里出现过的元素。D3(BJ) 参数表覆盖 1 到 94 号元素。
- **电解质**：水分子等中性溶剂可以。带固定净电荷的游离离子目前没有专门处理。
- **溶剂**：不支持隐式溶剂。
- **晶胞**：MD 里晶胞固定，没有恒压。
- **自旋**：SOC 支持。不带 SOC 的非共线自旋不能训练 H0。共线自旋（`nspin 2`）不能训练 H0，也就不能用读 H0 特征的短程头；填充锁也不支持两套自旋的能带标签。
- **电荷范围**：按每单位面积算，在训练数据最小的 `q` 到最大的 `q` 之间可靠，超出属于外推。
- **化学反应**：训练数据里必须有相应过程的构型。下结论前先把原子上的电荷和 DFT 比一比。
- **LAMMPS**：这套模型还没有导出接口，用自带的 MD 程序。

## 14. 附录：全部命令行参数

任何时候都以 `--help` 的输出为准。

### 14.1 `scripts/train_h0.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--root` | 必需 | 数据目录 |
| `--materials` | 必需 | 材料名，可以多个，空格分隔 |
| `--out` | 必需 | 新目录，或续跑的原目录 |
| `--soc` | 自动 | `yes` 或 `no`，两种帧都有时必须给 |
| `--train-ids` | 训练划分 | 指定训练帧 |
| `--holdout` | 验证划分 | 指定留出帧 |
| `--keep-symmetric` | 关 | 完全对称的帧也参与训练和评估 |
| `--epochs` | 1000 | |
| `--seed` | 17 | |
| `--cutoff` | 8 | Å |
| `--skin` | 0.5 | Å，消息传到 `cutoff + skin` |
| `--node-fade` | 0.8 | 传给原子的消息从 `0.8 × cutoff` 开始平滑衰减；`off` 关闭 |
| `--whole-grids` / `--no-whole-grids` | 开 | 径向基覆盖到 `cutoff + skin` |
| `--trunk-lmax` | 4 | 主干的最高角动量阶数 l，1 到 11：键方向的基和各层之间传递的特征都到这一阶。最后一次边更新交给输出头的分量由轨道决定，不由它决定；低于 4 时，这一次更新会自动多取所需的键方向阶数。越大越慢、越占显存。到 6 以后，`--onsite-sums` 就没有要补的了。电荷锁和短程头读主干的特征，能读的阶数不超过它，电荷锁至少需要 2 |
| `--widths` | 网络自带 | 换通道数，JSON 格式：`mid_widths`、`final_node_widths`、`final_edge_widths`，每项为 `{"l,宇称": 通道数}`；每张表要写全它的所有分量：前两张表有哪些分量由 `--trunk-lmax` 决定，`final_edge_widths` 由轨道决定 |
| `--onsite-sums` / `--no-onsite-sums` | 开 | 自环边传不了的在位分量由邻居求和给出 |
| `--onsite-spacing` | 0.5 | Å，其中高斯函数的间距 |
| `--onsite-rest` | 1 | meV，在位标签里网络表示不了的部分超过它就停 |
| `--score-every` | 25 | 每多少 epoch 评估并存盘 |
| `--loss` | `sampled` | 或 `full` |
| `--blocks` | 8192 | 每次更新抽样的壳层块数，或小于 1 的比例 |
| `--norm` | `shared` | 归一化方式 |
| `--peak-lr` | 2e-3 2e-3 | 主干、读出头 |
| `--schedule` | `plateau` | 或 `cosine` |
| `--patience`、`--cooldown` | 100、40 | plateau，单位 epoch |
| `--plateau-updates` | 关 | plateau 的等待、冷却和平滑时间，单位是更新步数 |
| `--threshold`、`--ema`、`--factor` | 0.05、0.1、0.5 | plateau：算作改善的比例、滑动平均权重、衰减倍数 |
| `--warmup-epochs` | 10 | cosine 时为总数的十分之一 |
| `--check-frames` | 5 | 启动时做旋转、反演检查的帧数 |
| `--stop-after` | 无 | 总共跑到这么多次更新就存盘停止 |
| `--resume` | 无 | 续跑的 `last.pt` |
| `--package` | `ictc_volth` | 网络代码包 |
| `--plain` | 关 | 不用快速算子 |
| `--labels-in` | `gpu` | 或 `memory` |

### 14.2 `ictc_volth.charge_lock.training`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--root`、`--out` | 必需 | 数据目录、输出目录 |
| `--mirror` | 无 | INPUT 的镜像目录 |
| `--materials` | 全部 | 逗号分隔 |
| `--epochs`、`--batch` | 300、8 | |
| `--lr`、`--lr-min`、`--warmup` | 1e-3、2e-5、5 | 预热单位是 epoch |
| `--clip` | 0.025 | 梯度裁剪 |
| `--plane-width` | 1.0 | Å，面平均势比较前的平滑宽度 |
| `--loss-weights` | `mu=1,dF=100,plane=1,cube=625,vac=1` | 填充锁的 `dF` 默认是 300，另有 `mean=1,plane_d=1,cube_d=625,low=0.1,where=1e-3` |
| `--eval-every` | 5 | |
| `--max-frames` | 0 | 调试用，只取少量训练帧 |
| `--resume` | 无 | 必须是 `--out` 里的检查点 |
| `--stop-after` | 0 | 本次最多跑多少 epoch |
| `--dtype`、`--es-dtype` | float32、float64 | 网络精度、静电求解精度 |
| `--cg-tol` | 1e-6 | 求解容差 |
| `--stationary-tol` | 1e-2 | 力差反传的第一次求解容差 |
| `--warm-start` / `--no-warm-start` | 开 | |
| `--seed` | 20261221 | |
| `--F`、`--layers`、`--rc` | 32、2、6 | 通道数、层数、截断 Å |
| `--neighbor-backend` | `vesin_torch_cell_list` | 邻居表实现 |
| `--start` | 无 | 从训练好的二次锁开始 |
| `--filling` | 关 | 填充锁。下面几项只能和它一起用 |
| `--fill-reach`、`--fill-ramp` | 10、200 | 带边在多大范围内取平均（Å）；多少次更新内逐渐引入 |
| `--lr-bands` | 3e-3 | 能带参数的学习率 |
| `--bands`、`--atoms` | 无 | 能带标签、原子占比标签的目录 |
| `--gap-start` | 训练帧带隙的中位数 | eV。没有 `--bands` 时为 0 |
| `--bond-term` | 从零训练为 `no` | 近邻耦合项。配合 `--start` 时只能是 `yes`，也不能给 `--gap-start` |
| `--low-smear` | 0.025 | eV |
| `--h0` 及 `--h0-*`、`--channels`、`--sigma` | 无 | 让锁也读 H0 特征的可选变体，默认路线不用 |

### 14.3 `ictc_volth.charge_lock.short_training`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--root`、`--lock`、`--out` | 必需 | |
| `--mirror`、`--materials`、`--levels` | 无 | 镜像目录；材料；计算设置的名字 |
| `--holdout` | 无 | 从训练里剔除的帧 |
| `--states` | `mean` | 或 `neutral` |
| `--kind` | `moments` | `moments`、`painn`、`h0`、`h0gnn`、`mace` |
| `--F`、`--nb`、`--layers`、`--rc` | 32、8、2、6 | 通道数、径向基数、层数、截断 Å。`mace` 的 `--nb` 只能是 8；读 H0 特征时 `--layers` 至少 2 |
| `--channels` | 8 | 只用于 `moments` 和 `h0gnn` |
| `--smooth` | `rc/2` | Å；`none` 为旧形式，把锁的中性能量整个扣掉 |
| `--mace-lmax`、`--mace-edge-lmax`、`--mace-correlation` | 3、3、3 | 特征最高角动量、边的最高角动量、乘积阶数 |
| `--h0`、`--h0-package` | 无、`ictc_volth` | |
| `--h0-rank`、`--h0-width`、`--h0-lmax` | 256、16、3 | 标量方向数、每个角动量块的通道数、最高角动量 |
| `--h0-base-rank` | 256 | 只用于 `h0` |
| `--h0-whiten`、`--h0-gate` | yes、no | |
| `--h0-chunk`、`--h0-cache`、`--h0-jac-host`、`--h0-hp` | 10、无、关、yes | 导数分块、缓存目录、导数放内存、快速算子 |
| `--epochs`、`--batch` | 1000、4 | |
| `--lr`、`--lr-min`、`--warmup` | 2e-3、1e-5、20 | |
| `--clip`、`--wd` | 2.5、0 | 梯度裁剪、权重衰减 |
| `--weights` | `E=1,F=100` | |
| `--eval-every` | 10 | |
| `--lock-tol` | 1e-10 | 算锁参考能的容差 |
| `--dtype`、`--seed` | float32、20261221 | |
| `--aimd`、`--aimd-boundary` | 无 | DFT 轨迹帧及其边界所属的结构 |

### 14.4 `ictc_volth.charge_lock.md`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lock`、`--init`、`--boundary`、`--steps`、`--out` | 必需 | |
| `--short` | 无 | 短程头。不给只剩电荷锁，不能当势函数用 |
| `--mu` / `--n` / `--source` | 三选一 | 恒电势 / 恒电荷 / 经电阻接电源 |
| `--rc-time` / `--resistance-ohm` | 无 | 电路模式二选一；续跑时沿用 |
| `--n0` | 自动 | 电路模式的初始电荷 |
| `--level` | 自动 | 计算设置的名字 |
| `--dispersion` | 自动 | 按短程头的记录加回；`none` 关闭；或直接写参数 |
| `--h0-package` | 检查点里的 | |
| `--dt`、`--t0` | 1.0、自动 | fs |
| `--T0` | 无 | 按该温度随机给初速度 |
| `--thermostat`、`--temperature`、`--friction` | none、无、0.01 | 摩擦单位 1/fs |
| `--seed` | 0 | |
| `--fix-com` | 关 | 固定质心 |
| `--cg-tol` | 1e-6 | 二次锁的求解容差 |
| `--fill-tol` | 1e-6 | 填充锁的求解容差 |
| `--smearing` | 与标签相同 | 填充锁，额外电子的电子温度，eV |
| `--es-tol`、`--es-dtype` | 1e-6、float32 | 静电精度；单精度求解失败会自动改用双精度 |
| `--no-warm-start` | 关 | |
| `--max-T`、`--max-force`、`--max-abs-n`、`--max-residual`、`--min-distance` | 关 | 自动停机条件 |
| `--every`、`--print-every` | 1、250 | 记录间隔、屏幕输出间隔，步 |

### 14.5 `scripts/` 里的其他程序

| 程序 | 参数 |
|---|---|
| `check_data.py` | `--root`、`--mirror`、`--bands`、`--atoms`；`--vacuum` 8.5 Å，用到的最长截断；`--cutoff` 8 Å，H0 网络的截断；`--orbitals 元素=文件 …` |
| `predict_h0.py` | `--h0`、`--out`；`--root` 加 `--id`，或 `--structure`；`--orbitals 元素=文件 …`；`--device`；`--plain` 不用快速算子 |
| `charged_bands.py` | `--lock`、`--n`；`--root` 加 `--id`，或 `--operators`、`--boundary`、`--electrons`；`--smearing`；`--level`；`--cutoff`；`--mesh` 2 2；`--kpoints 文件`；`--device`；`--out` |
| `md_report.py` | `runs [--layer-atoms M] 运行目录 …`；`circuit 运行目录` |
