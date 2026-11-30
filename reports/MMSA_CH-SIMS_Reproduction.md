# MMSA 在 CH-SIMS 上的复现结果

2026 年 11 月 25 日，太平洋时间

## 测试集指标

六个模型各完成了种子 1111–1115，共 30 次正式测试。训练、验证和测试集分别为 1,368、456 和 457 条。每格报告五个种子的均值 ± 总体标准差（ddof = 0）。六项指标统一按 MMSA CSV 的显示尺度乘以 100，例如 MAE 43.94 对应原尺度 0.4394。Acc_2、Acc_3、Acc_5 对应日志中的 `Mult_acc_2`、`Mult_acc_3`、`Mult_acc_5`。

| 模型 | Acc_2 | Acc_3 | Acc_5 | F1_score | MAE | Corr |
|:--|--:|--:|--:|--:|--:|--:|
| TFN | 77.33 ± 1.91 | 64.90 ± 2.23 | 37.73 ± 4.62 | 77.37 ± 1.87 | 43.94 ± 1.57 | 57.31 ± 1.68 |
| LMF | 77.11 ± 1.30 | 65.87 ± 0.50 | 39.30 ± 1.11 | 76.97 ± 1.08 | 43.88 ± 0.91 | 58.45 ± 1.99 |
| MFN | 77.24 ± 0.80 | 65.56 ± 1.40 | 38.47 ± 2.69 | 77.08 ± 0.70 | 44.12 ± 0.69 | 56.92 ± 0.70 |
| MulT | 77.37 ± 1.09 | 64.64 ± 0.74 | 37.94 ± 0.83 | 77.15 ± 0.80 | 44.32 ± 0.24 | 58.09 ± 1.07 |
| MISA | 76.98 ± 1.15 | 63.20 ± 1.02 | 36.32 ± 4.79 | 76.94 ± 1.06 | 44.97 ± 1.04 | 56.41 ± 0.72 |
| MAG-BERT | 69.37 ± 0.00 | 54.27 ± 0.00 | 21.23 ± 0.00 | 56.82 ± 0.00 | 58.96 ± 0.19 | 8.21 ± 8.25 |

从 `run_all.log` 和 `resume_remaining.log` 提取了 30 条模型与种子唯一对应的测试结果。TFN、LMF、MFN 的聚合值与各自的 CSV 一致，11 个补跑种子也逐项与保存的 CSV 一致。MulT 的前四个种子从首次训练的测试日志恢复，第五个来自新 Pod 中的补跑。

## 参考值对比

差值为复现均值减参考值。Acc_2 越高越好，MAE 越低越好。

| 模型 | 复现 Acc_2 | 参考 Acc_2 | Δ Acc_2（百分点） | 复现 MAE | 参考 MAE | Δ MAE | 来源 |
|:--|--:|--:|--:|--:|--:|--:|:--|
| TFN | 77.33 | 78.38 | -1.05 | 43.94 | 43.22 | +0.72 | MMSA 结果表 |
| LMF | 77.11 | 77.77 | -0.66 | 43.88 | 44.12 | -0.24 | MMSA 结果表 |
| MFN | 77.24 | 77.90 | -0.66 | 44.12 | 43.49 | +0.63 | MMSA 结果表 |
| MulT | 77.37 | 78.56 | -1.19 | 44.32 | 45.32 | -1.00 | MMSA 结果表 |
| MISA | 76.98 | 76.54 | +0.44 | 44.97 | 44.70 | +0.27 | M-SENA 表 4 |
| MAG-BERT | 69.37 | 74.44 | -5.07 | 58.96 | 49.20 | +9.76 | M-SENA 表 4 |

- TFN、LMF、MFN、MulT 使用 [MMSA 的 SIMS Unaligned 结果表](https://github.com/thuiar/MMSA/blob/master/results/result-stat.md#sims)。
- MISA 和 MAG-BERT 使用 [M-SENA 论文表 4](https://aclanthology.org/2022.acl-demo.20.pdf) 的 SIMS 数据。论文以原尺度报告 MAE，表中做了 ×100 换算。
- 前五个模型的 Acc_2 与各自参考值相差最多 1.19 个百分点。MAG-BERT 低 5.07 个百分点，五个种子的三个分类准确率与 F1_score 完全一致。该现象符合分类预测退化的表现，具体类别分布需要逐样本预测来核实。

## 环境与改动

- 实验使用 UCSD DSMLP 的 DSC180A 工作区和 GPU 容器镜像 `ghcr.io/ucsd-ets/scipy-ml-notebook:stable`。首个 Pod 使用 NVIDIA L40S 和驱动 570.211.01。补跑使用同一 GPU 级别，具体卡型未记录。
- 创建了独立 Conda 环境 `~/mmsa-py310`，使用 Python 3.10.22。激活前加载了 `/opt/conda/etc/profile.d/conda.sh`。`conda init` 更新了容器用户的 `.bashrc`。
- 从 PyTorch 的 cu128 索引安装了 PyTorch 2.7.1+cu128。用 pip 安装了 MMSA 2.2.1、einops 0.8.2 和 Transformers 4.57.6（安装时约束 `transformers<5`）。
- 上传 `unaligned_39.pkl` 作为 CH-SIMS 特征文件。SHA-256 验证通过，值为 `c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f`。
- 从 `google-bert/bert-base-chinese` 的修订 `8f23c25` 下载权重、配置和分词器文件，放在运行目录的 `bert-base-chinese/`。
- 在 MMSA 安装包的 `trains/singleTask/MULT.py` 中移除了 `ReduceLROnPlateau` 调用的 `verbose=True`。原文件备份为 `MULT.py.bak`。
- 训练使用 MMSA 默认回归配置和 `is_tune=False`，配置中只指定了已校验的特征路径。`run_all.py` 负责正式训练的模型顺序、日志和模型级续跑。`resume_remaining.py` 将补跑结果逐种子保存。
- 在登录节点以系统 CA 证书文件解决了 launcher 的证书验证问题。两次正式运行均以 `nohup` 启动。第一个 Pod 在 6 小时上限附近中断，保留了 19 个正式结果。新 Pod 的硬上限在启动时设为 12 小时，补齐了 11 个结果，完成时间为 11:50 PT。训练完成后释放了 GPU Pod。
- 正式训练前，TFN 在同一个种子 1111 上独立跑了两次。两次测试指标一致，Acc_2 为 80.09%，MAE 为 0.4249，耗时分别为 28.316 秒和 24.710 秒。M0 两次验证与正式 30 次运行分别计数。

## 完整 pip freeze

```text
certifi==2026.11.20
charset-normalizer==3.5.3
cloudpickle==3.1.3
easydict==1.14
einops==0.8.2
filelock==4.1.0
fsspec==2026.9.0
hf-xet==1.8.0
huggingface_hub==0.36.2
idna==3.20
Jinja2==3.1.6
joblib==1.6.0
MarkupSafe==3.0.3
MMSA==2.2.1
mpmath==1.3.0
networkx==3.4.2
numpy==2.2.6
nvidia-cublas-cu12==12.8.3.14
nvidia-cuda-cupti-cu12==12.8.57
nvidia-cuda-nvrtc-cu12==12.8.61
nvidia-cuda-runtime-cu12==12.8.57
nvidia-cudnn-cu12==9.7.1.26
nvidia-cufft-cu12==11.3.3.41
nvidia-cufile-cu12==1.13.0.11
nvidia-curand-cu12==10.3.9.55
nvidia-cusolver-cu12==11.7.2.55
nvidia-cusparse-cu12==12.5.7.53
nvidia-cusparselt-cu12==0.6.3
nvidia-ml-py3==7.352.0
nvidia-nccl-cu12==2.26.2
nvidia-nvjitlink-cu12==12.8.61
nvidia-nvtx-cu12==12.8.55
packaging @ file:///home/conda/feedstock_root/build_artifacts/bld/rattler-build_packaging_1785888127/work
pandas==2.3.3
python-dateutil==3.0.0
pytz==2026.6
PyYAML==6.0.4
regex==2026.9.29
requests==2.34.2
safetensors==0.8.0
scikit-learn==1.7.2
scipy==1.15.3
six==1.17.0
sympy==1.14.0
threadpoolctl==3.8.0
tokenizers==0.22.2
torch==2.7.1+cu128
tqdm==4.70.1
transformers==4.57.6
triton==3.3.1
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
```
