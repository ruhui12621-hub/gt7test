# GT7 勒芒 30 分钟赛（WTC 700）自动驾驶研究交接文档

**更新时间**：2026-12-25  
**仓库**：`https://github.com/ruhui12621-hub/gt7test`  
**测试状态**：`111/111` 单元测试全部通过（`python -m unittest discover -s . -p "test_*.py"`）

---

## 1. 当前核心成果与实机验证里程碑

系统已从早期纯视觉黄线跟随，全面升级为 **「60 Hz Salsa20 UDP 坐标闭环最优控制 + 离线物理仿真 ILC 自迭代 + PyTorch 神经网络多车避障/尾流联合 MPC + 全自动进站换胎停油」** 完整栈。

### 1.1 已验证实机成绩（PS5 实机，勒芒 WTC 700 30 分钟赛）
| 车型与配置 | 实测最佳圈速 / 名次 | 直道极速 | 油耗 / 进站策略 | 关键验证结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Nissan R92CP '92**<br>`PP 699.96` · `493 PS / 901 kg` · `IM` 半雨胎 | **P3 领奖台 + 全场最快圈 `4'40.631`** (`R92_GO_L6`)；第 1 圈 `4'43.516` (`P20→P10`)；`WIN3_L2` **14/14 分段全 `ok`** | `248–258 km/h` | `~23%/圈`（4 圈/箱，**1 停**） | 最稳夺冠基准车；0 路肩罚时；全自动进站换新 IM 白胎 + 停油 + 出站暂停全流程实机打通；距 P1 仅 `+20.5 s`（纯速度已超 AI 最快圈 `1.0 s`） |
| **R34 GT-R V·spec II Nür '02**<br>`VRH35Z-R92CP` 移植 · `1,001 PS / 1,083 kg` · 四驱 · `IM` 胎 (`PP 697–700`) | 干净校准圈 `4'58.616`（保时捷弯保守限速 `0.78` 时）；**`2–10 km` 净快 R92CP `-13.0 s`** | **`311–314 km/h`** | `28.3%/圈`（`FM1` 3.5 圈/箱，**1 停**） | 直道爆发力碾压级，9,050 m 限速 `245 km/h` 后平稳通过；保时捷弯边界已测出（`0.78` 过稳、`0.94` 湿地打转，甜点 `0.85–0.86`；拉满尾翼/悬挂后可进一步上探） |
| **Ferrari 330 P4 '67**<br>`PP 699.93` · `571 PS / 792 kg` · `IM` 胎 | 首圈 `4'52.316`（含发车砂石丢 `11.8 s`） | `308–314 km/h` | `FM1: 44.6%/圈`；`FM6: 26.8%/圈`（**1 停**） | 老车刹车弱（`~8.8 m/s²`，需 `--brake-scale 0.76`）且下压力小，容错率低于 R92CP |

---

## 2. 系统架构与核心新增模块

### 2.1 60 Hz UDP 遥测与闭环最优控制
- `gt7_telemetry.py`：零第三方加密依赖的 60 Hz GT7 Salsa20 UDP 解析器，输出世界坐标 `(x, y, z)`、速度 `(vx, vz, speed_kph)`、实时油量 `fuel_pct`、圈数 `lap`、`on_track`、`paused` 状态位。
- `udp_driver.py`：
  - 基于 **3,838 条实机 PS5 样本（`50–265 km/h`）** 拟合的 GT7 手柄非线性随速转向增益 `gt7_steer_scale(v_kph)`（`62.5 kph: 310k → 237.5 kph: 2.50M → 262.5 kph: 2.59M`），将横向中位跟踪误差压至 **`0.40–0.52 m`**。
  - 支持 `--grip-scale`、`--brake-scale`（适配复古刹车/街车底盘）、`SPEED_CAPS`（对极速 `> 265 km/h` 车型在 `8,850–9,300 m` 自动限速 `245 km/h` 防复位）、`0.16 s` 延迟匹配制动前瞻。
- `udp_track.py` / `min_curvature_line.py`：1 m 精度勒芒赛道参考线与最小曲率走线生成。
- **已标定赛道地图（`.npz`）**：
  - `track_udp.npz`：基础 1 m UDP 赛道中心参考线；
  - `track_udp_opt.npz`：**R92CP '92** 离线 ILC 优化地图（干地 `4'41.05` / 高延迟 `0.24 s` `4'41.25` / 大雨 `5'11.15` 三场景全部 `0` 路肩罚时、`0` 冲出）；
  - `track_udp_330p4.npz`：**Ferrari 330 P4 '67** 专用地图；
  - `track_udp_r34.npz`：**R34 GT-R '02 (`VRH35Z`)** 专用地图。

### 2.2 离线物理仿真、ILC 自迭代与分段审计
- `offline_sim.py` / `offline_optimizer.py` / `ilc_calibrator.py` / `curb_limits.py`：
  - 闭环离线仿真器，内置 R92CP 实测加速曲线、IM 胎制动上限（`11.4 m/s²`）、非线性随速转向模型、每米严格路肩禁区（`STRICT_CURB_ZONES`）。
  - **四处实机硬安全上限**（严禁在后续迭代中放开）：
    1. `7,500–8,050 m`（Mulsanne 下坡重刹）：`mu_map <= 0.85`
    2. `8,850–9,350 m`（Indianapolis 高速右弯）：R92CP `mu_map <= 1.14`；极速 `> 265 km/h` 车型强制 `SPEED_CAPS <= 245 km/h`
    3. `9,750–10,150 m`（Arnage）：`mu_map <= 0.92`
    4. `13,180–13,480 m`（Ford Chicane 2 红色香肠路肩）：`mu_map <= 0.72`（彻底清零红路肩切弯罚时）
- `sector_audit.py`：每圈完赛自动运行，对比实机与离线期望到达时间表（每 `1,000 m` 一段），高亮 `diff > 1.2 s` 或 `v_min` 异常段，严格追查 Sim-to-Real 差异。

### 2.3 神经网络多车感知 + 尾流/超车/弯道联合 MPC
- `traffic_model.py` / `train_traffic_model.py` / `traffic_net.pt`：
  - 轻量 4 层 PyTorch CNN（`TrafficNet`，约 45k 参数，CPU 单帧推理 **`1.79 ms`**），使用实机赛帧 + HSV 色相/去饱和/翻转增强 + 树冠天空难负样本训练，验证集准确率 **`97.5%`**，彻底替代只认红车的旧启发式规则。
  - `TrafficMPC` 统一联动：**直道远距吃尾流 (`draft`) → 贴近提前 `1.2 s` 按“柏油空道度 (`>= 0.72`) + 前车偏移 + 下一个 `280 m` 弯道外线加分”全油门切出 (`pass_fast`) → 弯道侧移硬限幅 `1.55 m`（直道 `2.4 m`）防止拉进砂石区 → 2 帧防抖确认**。
- `vision_student.py` / `teacher_dataset.py` / `vision_student.pt` / `vision_student.onnx`：UDP 当老师训练的纯视觉学生网络原型。

### 2.4 全自动极速进站与精准换胎停油
- `pit_control.py` + `pit_waypoints.npy`：
  - 新增 `compute_pit_speed_profile`：对 510 m 进站通道按真实曲率与抓地极限求解速度曲线（前 400 m 保持高速、晚刹进最后 60 m S 弯 `64–69 km/h`），进站引导耗时从旧版 `78 km/h` 均速的 `23.54 s` 压缩到 **`12.04 s`（单次进站直省 `11.50 s`）**。
  - `pit_autodrive_active(frame)` 已用真实 PS5 截图校准底部白色「不更换」按钮与 5 格深色胎条。
- `pit_service.py`：
  - `drain_latest_packet(tel)`：每拍清空 60 Hz UDP socket 积压队列，彻底解决 45 s 旧包延迟导致的停油/出站漏检；
  - 显式 `up` + `cross` 选中全新 **IM 胎**（绝不误点「不更换」）；
  - **双向硬校验**：必须观测到 `seen_box_stop`（工位停车或油量上涨）+ 提前 `6%` 预判停油（补偿 GT7 拔枪延迟）+ 出站后循环校验 60 Hz UDP **`pkt["paused"] == True`**（防止 GT7 维修区动画吞掉 `options` 键）。

---

## 3. 运行环境与常用命令（Windows PowerShell 5.1）

> **注意**：Windows PowerShell 5.1 **不支持 `&&`**，请使用 `;` 分隔命令。PS5 局域网 IP：`192.168.123.8`。

### 3.1 通用环境变量与单元测试
```powershell
Set-Location 'C:\Users\admin\Documents\Codex\2026-12-21\https-github-com-ruhui12621-hub-gt7test\work\repo'
$env:PYTHONPATH='C:\Users\admin\Desktop\新建文件夹\ChiakiForge-Windows-x64\ChiakiForge;C:\Users\admin\Documents\Codex\2026-12-20\obs-2\work\lib;C:\Users\admin\Documents\Codex\2026-12-20\obs-2\work;C:\Users\admin\Documents\Codex\2026-12-21\https-github-com-ruhui12621-hub-gt7test\work\repo'
python -m unittest discover -s . -p "test_*.py"
```

### 3.2 R92CP '92 比赛发车命令（推荐最稳冲冠配置）
```powershell
# 第 1 圈（起跑线暂停状态，已内置 grid_wait 发车位保护）
python work\repo\run_traffic.py C:\Users\admin\Documents\Codex\2026-12-20\obs-2\work work\RUN_L1 `
  --seconds 340 --speed 85 --start 0 --resume --rolling-start --one-lap --auto-mu --tire IM `
  --telemetry 192.168.123.8 --udp-driver --v-top 274 --track-map work\repo\track_udp_opt.npz

# 第 2 / 3 / 5 / 6 / 7 圈（终点线暂停状态）
python work\repo\run_traffic.py C:\Users\admin\Documents\Codex\2026-12-20\obs-2\work work\RUN_L2 `
  --seconds 360 --speed 150 --start 0 --resume --one-lap --auto-mu --tire IM `
  --telemetry 192.168.123.8 --udp-driver --v-top 274 --track-map work\repo\track_udp_opt.npz

# 第 4 圈全自动极速进站（不要加 --one-lap！剩 2 圈用 --pit-laps-left 2，剩 3 圈用 3）
python work\repo\run_traffic.py C:\Users\admin\Documents\Codex\2026-12-20\obs-2\work work\RUN_L4_pit `
  --seconds 360 --speed 150 --start 0 --resume --auto-mu --tire IM `
  --telemetry 192.168.123.8 --udp-driver --v-top 274 --grip-scale 0.98 `
  --track-map work\repo\track_udp_opt.npz --pit-in --pit-laps-left 3 --pit-tire-taps 1

# 每圈完赛后必跑分段审计
python work\repo\sector_audit.py work\RUN_L2
```

### 3.3 R34 GT-R '02 (`VRH35Z`) 发车命令
```powershell
python work\repo\run_traffic.py C:\Users\admin\Documents\Codex\2026-12-20\obs-2\work work\R34_L1 `
  --seconds 340 --speed 160 --start 0 --resume --one-lap --auto-mu --tire IM `
  --telemetry 192.168.123.8 --udp-driver --v-top 315 --grip-scale 0.92 --brake-scale 0.82 `
  --track-map work\repo\track_udp_r34.npz
```

---

## 4. 关键踩坑记录（交接必读）

1. **务必使用保险杠视角（Bumper Cam）**：`TrafficNet`、`corridor_clearance` 与旧版 `--rolling-start` 均基于保险杠视角训练；追尾视角（Chase Cam）下车尾/尾翼会遮挡画面并导致 `--rolling-start` 延迟接管。
2. **GT7 燃料地图 MFD 方向**：最后一页（第 6 页，从第 1 页按 `left × 1` 直达）为燃料地图；**按 `up` 是 `1 → 6`（省油 LEAN）**，按 `down` 是 `6 → 1`（动力 POWER）。
3. **发车位 `s ≈ 13.5 km` 误触发完赛**：已在 `run_traffic.py` 增加 `grid_wait` 保护（起点 `> 13,000 m` 时等待真正过线进入 `< 3,000 m` 后才开启完赛检测）。
4. **进站停油过冲**：GT7 按 `cross` 停油后仍有 ~1–1.5 s 拔枪延迟，已在 `pit_service.py` 提前 `6%` 触发停油（如仍偏多可调至 `8–9%`）。
5. **高速车 `9,050 m` 自动复位**：GT7 手柄随速转向表仅标定到 `265 km/h`，高速车在 `280–296 km/h` 进 Indianapolis 右弯会外推失准，已在 `udp_driver.py` 的 `SPEED_CAPS` 中统一限速 `245 km/h`。

---

## 5. 下一步最高收益行动清单

1. **R92CP '92 稳拿 P1 冠军**：当前纯速度（`4'40.631` FL）已超 AI 最快圈，上次 `P3 (+20.5 s)` 仅因 L3 `9–10 km` 失误（`-10.4 s`）、L5 出站段慢速（`-7.9 s`）及多加了 `0.8` 圈冗余油（`-4 s`）。直接复跑一场干净 7 圈即可稳拿 **P1**。
2. **R34 GT-R '02 (`VRH35Z`) 压榨 `4'30` 级极限**：
   - 在车辆设置里拉高后尾翼/前下压力 + 四驱扭矩改回 `35:65–40:60` + 悬挂自然频率 `3.10/3.25`、防倾杆 `7/8`；
   - 将 `track_udp_r34.npz` 的保时捷弯（`10.8–12.8 km`）设在甜点 **`0.85–0.88`** 并切回**保险杠视角**实测；
   - 若直道与弯道同时打通，有望成为全库最快 1 停神车。
3. **补全 `265–315 km/h` 高速段随速转向标定**：用 R34 / 330 P4 的实机高速遥测补齐 `gt7_steer_scale(v_kph)` 在 `265–315 km/h` 区间的数据点，届时可解除或提高 `9,050 m` 的 `245 km/h` 限速。
