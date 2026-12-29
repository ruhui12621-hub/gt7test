# 勒芒 WTC 700 程序交接

适用于 Windows、GT7 勒芒 30 分钟、R34（`car_id=210`）和 IM 轮胎。下列命令在仓库根目录用 PowerShell 执行。工程约束见 [AGENTS.md](AGENTS.md)。

**只检查程序时，执行前两节即可。** `async_runner.py` 在视频就绪、控制器返回 `READY` 后会发送确认键。它不会检查菜单当前高亮的选项。启动前必须核对游戏状态。

## 1. 安装与离线验证

推荐使用 Python 3.12。`requirements.txt` 包含 NumPy、OpenCV 和 PyTorch。CPU 版 PyTorch 即可。实机所需的 `menu` 和 `video` 接口由外部程序提供。

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s . -p "test_*.py" -q
if ($LASTEXITCODE) { throw "Unit tests failed" }
python verify_lemans.py
if ($LASTEXITCODE) { throw "Lap verification failed" }
```

每次启动实机或提交前都要通过这两项验证。`verify_lemans.py` 使用 `track_udp_r34_ilc.npz` 和 `profiles/car_210_r34.json`，要求完成整圈且 `off_track_steps=0`。离线模拟不覆盖真实菜单、雨战、交通或进站后的换胎效果。

## 2. 实机连接与只读检查

安装 [ChiakiForge](https://github.com/ruhui12621-hub/ChiakiForge) 与配套的 [控制器接口](https://github.com/ruhui12621-hub/chiaki-ng-controller)，连接 PS5 和 OBS 采集源。把以下三个示例值换成本机实际配置。两个路径分别指向能导入 `menu` 和 `video` 的目录。遥测使用 UDP 33739/33740。先确认没有其他驾驶进程占用接口。

```powershell
$env:CHIAKI_API = 'D:\ChiakiForge\api'
$env:OBS_API = 'D:\OBS\lib'
$env:PS5_IP = '192.0.2.10'
$env:PYTHONPATH = "$env:CHIAKI_API;$env:OBS_API;."
python -c "import menu,video; print(menu.call('status')); print(video.capture()[0])"
@'
import os
from gt7_telemetry import GT7Telemetry
tel = GT7Telemetry(os.environ["PS5_IP"], timeout=0.5)
try:
    for _ in range(6):
        pkt = tel.poll()
        if pkt is not None:
            print({k: pkt[k] for k in ("car_id", "on_track", "paused", "lap", "fuel_pct")})
            break
    else:
        raise SystemExit("NO_PACKET")
finally:
    tel.close()
'@ | python -
```

这些命令不发送游戏按键。核对 `READY`、16∶9 画面和新鲜遥测。采集帧超过 400 毫秒会被拒绝，视觉模块统一处理为 960×540。检查画面时确认是车头视角，名次、倒计时、四轮胎条和燃油图可读。`NO_PACKET`、`BUSY`、菜单不明或视频停滞时先排查连接。

## 3. 启动、续跑和停止

确认游戏已暂停且选中了正确的继续选项。每次启动都创建新目录，避免覆盖旧 CSV。以下示例仅用于滚动发车，假设当前燃油图是 FM1。

```powershell
$run = Join-Path '..' ('wtc700_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
$common = @('--telemetry', $env:PS5_IP, '--track-map', 'track_udp_r34_ilc.npz',
            '--profile', 'profiles/car_210_r34.json', '--seconds', '2300',
            '--tire', 'IM', '--auto-mu', '--auto-strategy', '--total-laps', '0',
            '--stop-on-overtaken')
python -u async_runner.py $run @common --initial-fm 1 --rolling-start 2>&1 | Tee-Object "$run.log"
```

- **普通续跑**　重新生成 `$run`，复用 `$common`，去掉 `--rolling-start`。`--initial-fm` 必须与实际燃油图一致，取值 1 至 6。重启会重置名次基准、油耗估计和已进站标记。可用 `--resume-hud 0.395 0.667 0.667` 传入已核实的路面湿度、四轮最大磨损和前轮最大磨损，三项均为 0 到 1 的比例。示例数值只适用于对应的暂停状态。换胎后不得沿用旧胎磨损。
- **进站相关误停**　确认是进出站掉位导致的旧暂停，核对“继续”后直接续跑，附加 `--pit-exit-grace`，恢复并线控制、已进站标记和 30 秒名次静默期。普通掉位不可加此参数。
- **圈数和油量**　`--total-laps 0` 先按 7 圈规划，再依据倒计时调整。正整数固定规划圈数。`--fuel-per-lap` 以油箱百分比指定 FM1 单圈消耗，用于实时策略。初始进站规划仍读取车辆配置。`--seconds` 限制程序运行时间，不能据此认定比赛结束。
- **主动停止**　在另一终端将 `$run` 指向实际运行目录，执行 `Set-Content -LiteralPath (Join-Path $run 'stoprun') -Value 'stop' -Encoding ascii`。主循环读取后退出并尝试暂停。站内服务期间要等控制返回主循环。等待进程退出，再用第二节检查 `paused=True`。不要反复发送 Options。

- **计时赛制冲线**　WTC 700 自动圈数模式在第 5 圈及以后，若倒计时持续归零至少 2 秒、终点前仍有近期归零读数、车辆已到 13,300 米以后，且 UDP 圈号递增一圈，则记录 `RACE_FINISH` 并释放驾驶接口，跳过暂停和后续切换视角。单独归零仍要跑完当前圈。名次和最终成绩以游戏结算页为准。

## 4. 掉位与进站

`async_runner.py` 的 `RankGuard` 只使用新画面。稳定 0.45 秒建立或更新最佳名次，连续掉位 1 秒触发 `OVERTAKEN_STOP`。有效读数中断超过 0.4 秒会重置确认计时。

**仅在进站策略已启用的进站圈，从 12,500 米起，经站内服务到出站后 30 秒，掉位直接继续，不报告、不暂停。** 随后重新建立名次基准，不补报静默期事件。此规则只针对掉位。选胎失败、车辆失控和采集故障仍要处理。

`strategy_model.py` 规划停站，`pit_control.py` 和 `pit_waypoints.npy` 引导入站，`pit_service.py` 接手按键。第 2 圈起，前胎磨损达到 75% 且连续 5 次检查成立时可触发额外进站。检查间隔约 4 秒。末圈或已确认剩余不足 180 秒时，取消尚未驶入维修通道的自动进站。

| 日志 | 含义与处理 |
| --- | --- |
| `PIT_MODAL_SEEN` | 已看到选胎界面。等待菜单稳定，按上，连续两帧确认 IM 选中且“不更换”未高亮。 |
| `PIT_TIRE_SELECTION_UNVERIFIED` / `PIT_TIRE_INPUT_FAILED` | 三次选择仍无法核实，或确认按键失败。检查 `pit_modal_before.jpg` 和 `pit_selection_*.jpg`，禁止盲按确认。 |
| `PIT_TIRE_REQUESTED` / `PIT_PLAN` | 仅代表已请求换胎、已计算加油目标。用 UDP 的 `fuel_pct` 单独核实实际油量。 |
| `PIT_EXIT_ROLLING` | 恢复驾驶控制并启动掉位静默期。换胎复核由后台任务执行。 |
| `PIT_TIRE_CONFIRMED` | 入站前后各有至少三帧有效胎条。出站连续三帧四轮磨损都不超过 15%，最严重磨损相对入站前下降至少 15 个百分点。 |
| `PIT_TIRE_UNVERIFIED` 或缺失确认日志 | 尚无充分证据。检查原始画面和四轮读数，不能把加满油、HUD 消失、滤波归零或按键回执当作换胎成功。 |
| `PIT_MODAL_TIMEOUT` / `PIT_SERVICE_TIMEOUT` | 进站流程未能正常交还控制。核对实际菜单、控制器和 UDP 暂停标志后再处理。 |

选胎识别针对 IM 菜单布局。更换轮胎种类、视角或 HUD 布局后，先用保存的画面验证识别。胎条从上往下变红。`mfd_nav.detect_tire_wear` 返回左前、右前、左后、右后四轮读数。在“不更换”仍显示白底的布局中，同时核对 IM 外框、指针、绿色标志，并排除下方指针。已用实机进站录像复核识别结果，修正后全自动进站仍待实机复跑。

## 5. 复盘与维护

```powershell
python spot_check.py $run --top 1
```

短段可追加 `--lap` 和具体圈号。每圈或每段对照 `udp_60hz.csv` 与 `v_*.jpg`，检查最慢的一公里及前后各 2 秒。普通掉位另看事件前 5 秒，必要时跨段追溯。视觉进程先于驾驶启动，帧序号与 CSV 秒数可能有偏差，可用文件写入时间和画面倒计时校准。短段未生成完整分段报告时直接检查原始数据。

| 现象 | 优先检查 |
| --- | --- |
| 误读名次、计时或磨损 | `mfd_nav.py`、`camera_view.py`、`async_runner.py`。比对 `frame`、`rank`、`remaining_s`、`bumper` 和原始画面。 |
| 变线后减速或跟车急刹 | `traffic_model.py`、`mpc_driver.py`。检查 `obs_ds`、`obs_dy`、`mu_eff`、`brake_min` 和前后轮滑移。第二段直道 5,480–5,770 米仅在高速、低滑移和较高抓地力下放慢抓地力估计下降速度。 |
| `OFF_TRACK_STOP`、转向摆动或冲出赛道 | `udp_driver.py`、`mpc_driver.py`、`udp_track.py`。对照 `lat_err`、`steer`、`yaw_rate`、`v_target` 与路肩画面。 |

普通掉位先复盘、优化、通过验证后续跑。严重撞车或大幅冲出赛道按 [AGENTS.md](AGENTS.md) 处理。`--auto-ilc-loop` 只用于无车计时赛，启用后会关闭自动比赛策略并可能更新赛道文件。原始遥测、采集帧和运行日志保留在仓库外。
