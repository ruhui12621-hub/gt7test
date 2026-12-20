# GT7 勒芒测试用 ChiakiForge 接口

[Windows 整合包](https://github.com/ruhui12621-hub/ChiakiForge/releases/latest) · [上游说明](https://github.com/ruhui12621-hub/ChiakiForge/blob/main/BACKGROUND.md) · [接口源码](https://github.com/ruhui12621-hub/ChiakiForge/tree/main/api)

## 启动与检查

完整解压到新目录，保留外层 Start-ChiakiForge.bat 和内层 ChiakiForge 的相对位置。第一次使用要配对 PS5，在 OBS 当前场景启用采集卡视频源。已运行的 OBS 不会自动载入新版。切换前保存进度，退出最后一个关联 OBS 可能使 PS5 待机。

双击外层批处理，或在内层目录运行一次 `python start.py --background`。直接打开 obs64.exe 可能缺少插件路径。以下示例使用 Windows PowerShell 和 Python 3.10+，请替换整合包路径。

~~~powershell
$forge = 'D:\ChiakiForge-Windows-x64\ChiakiForge'
Set-Location -LiteralPath $forge
python menu.py status
python video.py status
python video.py --step 2 -o frame.png
~~~

- 手柄返回 READY，视频应单独返回 ok=true。失败时不要读取旧 PNG。默认设备为 UGREEN 95348，其他型号需在启动前设置 `$env:CHIAKIFORGE_VIDEO_DEVICE = '设备型号'`。
- 直接取帧无需打开 WebSocket 或虚拟摄像机。只读 MCP 客户端可参考 mcp.example.json，调用 ps5_video_status 和 ps5_frame。它们使用同一个插件，不能发手柄指令。

## 用游戏画面读取行车线与赛段

在 **gt7test 仓库根目录** 打开 PowerShell，安装分析依赖，指定可信的整合包目录。此示例仅读取一帧。

~~~powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = 'D:\ChiakiForge-Windows-x64\ChiakiForge'
@'
import cv2, numpy as np, video
from replay import line, position
from reference import aim
from lemans import zone

meta, raw = video.capture(timeout=1, pixels=True)
w, h = meta["width"], meta["height"]
if abs(w/h - 16/9) > .01:
    raise ValueError("Expected a 16:9 game feed")
rgba = np.frombuffer(raw, np.uint8).reshape(h, w, 4)
frame = cv2.cvtColor(cv2.resize(rgba, (960, 540)), cv2.COLOR_RGBA2BGR)
print(meta["frame"], meta["age_ms"], zone(position(frame)), line(frame), aim(frame))
'@ | python -
~~~

使用保险杠视角、黄色行车线和右上角完整地图。zone 为粗略赛段。两项偏移以画面中心为零，右正左负，单位为像素。None 表示未识别。

首弯按约 5 Hz 采样，将最近五个 `(time.monotonic(), line(frame), aim(frame))` 元组组成列表传给 `forecast.right_warning(samples)`。仅在起点右弯观察。False 也可能表示数据不足。

frame 是渲染序号，age_ms 是发布后的帧龄。两者不能排除采集卡冻结。60 FPS 下三阶段取帧理论上限约 20 次/秒。本机实测频率见下文，总延迟待测。

## 重试、驾驶和停止

**以下操作会改变游戏状态。** 在 ChiakiForge 内层目录逐条执行。确认单人暂停菜单选中“继续”且右侧为“重试”，再用 `python menu.py right`。重新取帧核实选中“重试”后，才用 `python menu.py cross`。

下列 Python 示例会给约半秒轻油门，仅在确认车辆可驾驶时运行。

~~~python
from menu import Driver
from time import sleep

with Driver() as pad:
    for _ in range(15):
        pad.update(steer=0, throttle=55, brake=0, lease_ms=200)
        sleep(1/30)
    pad.update()
~~~

| 参数 | 操作 | 范围 |
|---|---|---|
| steer | 左摇杆横轴，负左正右 | -32768 到 32767 |
| throttle | R2 油门 | 0 到 255 |
| brake | L2 刹车 | 0 到 255 |
| lease_ms | 指令有效期，默认 200 ms | 50 到 500 ms |

每次更新完整指定三个轴，未指定的轴归零。驾驶刷新要与预测采样分开，5 Hz 的间隔已达到默认有效期。取帧超时或画面冻结时立即停止刷新旧指令。

**停止**时结束驾驶循环并关闭 Driver，必要时用 `python menu.py stop` 释放接口输入。它不暂停游戏，也不释放实体手柄。确认仍在比赛中后，单独执行 `python menu.py options` 并取帧核实暂停。首弯短跑到邓禄普桥就停。

## 排查

| 现象 | 检查项 |
|---|---|
| READY 但 Video API offline | 查 OBS 日志是否加载 forge-frame.dll。中文目录使用[修复后的启动器](https://github.com/ruhui12621-hub/ChiakiForge/commit/ffb93f8ece3845749a98976ebd9ad9460ffb0003)，它从 OBS/bin/64bit 用相对路径寻找插件。 |
| No active UGREEN 95348 input | 检查当前场景、源可见性和设备型号。 |
| BUSY 或 OFFLINE | 检查是否已有控制进程、Chiaki 是否连接 PS5，以及托盘 AI Menu API 开关。 |

不要上传 menu.endpoint、配对信息或包含账号的画面。

## 修复后本机实测

安装 ffb93f8 版本后，手柄 READY、视频在线。OBS DirectShow 输出 2560×1440。60 次串行取帧和旧版识别分析合计 19.21 Hz，等待中位数 46.94 ms、P95 为 49.94 ms。这次测量在起跑前进行，未测 PS5 到手柄的完整延迟。首弯直接取帧使用 [dunlop.py](dunlop.py) 的颜色阈值，旧版虚拟摄像机阈值曾把草地识别成行车线。
