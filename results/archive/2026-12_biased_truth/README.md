# 归档目录：`2026-12_biased_truth`（旧二阶真值缓存下的历史验证集结果）

> **归档日期**：2026-12-11
> **归档依据**：三阶 NURBS 真值阶数一致性审计记录（详见论文 Supplementary Note 1 与 `results/gate_b_h6_deg3_check.json`）
> **权威替代结果**：均位于上级目录 `results/*_deg3*.json` 及 `results/surfaces/*_deg3*_cp.pt`；**论文声称一律以审计后的三阶 `[3,3]` 判定为准**。

---

## 本目录结果存在的三处完整性缺陷（只作历史审计留档，不得直接用于论文主声称）

1. **评分与拟合所用的真值缓存有阶数偏差**：
   - 旧真值缓存 `data/clean_pool/nurbs_8x8_cache.pt`（仍原样保留于 `data/clean_pool/`）是按 **二阶 NURBS `[2,2]`** 拟合的（原 `scripts/forward_models.py:343` 与 `scripts/fit_clean_pool_nurbs.py:82` 写死 `[2,2]`），而下游所有评估均按 **三阶 `[3,3]`** 解读。
   - 在全部 208 面 QC 合格镜上，同一组控制点按 `[2,2]` 与 `[3,3]` 解读相差中位数 `0.1688 mrad`（最大 `0.3205 mrad`）；旧缓存按 `[3,3]` 评估与真正三阶重拟合相差中位数 `0.1536 mrad`（大于主终点门槛 `Δmin = 0.05 mrad`），且会把镜面法向幅值系统性压平约 5%。
2. **旧 `#4b` 150 步版与 300 步版使用的训练照片池不同**：
   - PAINT 的 `DatasetSplitter._get_balanced_splits` 对 `list(set)` 做 shuffle，受 `PYTHONHASHSEED` 跨进程漂移影响；`kcurve_*_H6.json`（150 步）与 `kcurve_*_H6_map300.json`（300 步）的训练照片池不一致（`east_west` $K=10$ 0/23 面一致），故原「`id_random` 对步数敏感」把步数与换图混在了一起（审计重跑 R3 已证伪：84/85 面在 56–110 步即收敛，300 步 vs 2000 步 3D 均值差 ≤ `0.0001 mrad`）。
3. **旧 `#4b` 300 步版的 Langevin 字段是从 150 步版复制拼接的**：
   - 旧 `slurm/run_kcurve_map300.slurm` 用 `--skip-langevin` 跑 MAP，再从 150 步版 JSON 直接复制 `langevin` 字段，导致 300 步版 JSON 内 MAP 与 Langevin 对应的训练照片不同。
4. **旧流程未保存重建控制点与未见角照片编号**：
   - 门槛 A（`gate_a_*.json`）与 Open #4 Stage 2（`open4_*.json`）不重跑，由审计后的 `#4b`（`results/kcurve_*_H6_deg3_map300.json`）与后续 `Open #6 / E1` 取代，旧数字仅作历史过程参考并注明「评分用的真值有偏差」。

## 审计后判定对比摘要（全部零翻转）

- **Open #4b（实拍 K 曲线）**：三套划分维持 **C / C / C**，总判定维持 **混合（mixed）**；收益均值由 `+0.0631 / +0.0496 / +0.0554` 修正为 **`+0.0487 / +0.0307 / +0.0358 mrad`**；同批照片 Langevin $K=10$ 覆盖率 `86.0% / 86.5% / 82.2%`（均无 `<80%` 报警）。
- **Open #4c（仿真对仿真）**：三套划分维持 **A / A / A**，总判定维持 **A**；收益均值由 `+0.1857 / +0.2166 / +0.1851` 修正为 **`+0.2002 / +0.2327 / +0.2043 mrad`**；CRN 优化未达全为 `0%`。
- **Gate B H6**：`results/gate_b_*.json` 保留于上级目录作为锁定 H6 参数来源（不重校准），其换用 `[3,3]` 真值后的误差检查记于 `results/gate_b_h6_deg3_check.json`（KL 增 `+0.0033~+0.0061`，光斑准确率仍在 `89.1–90.2%`，经研究者 R4 门禁批准不重校准）。
