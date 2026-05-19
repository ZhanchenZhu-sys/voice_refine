
##  1. 输入说明

### `--bad_vocal`

需要被修正的演唱音频。

### `--good_vocal`

参考演唱音频。程序只读取它的实时 F0 / MIDI 轨迹，不会修改 good vocal 音频本身。

### 输入要求

建议：

- bad 和 good 最好已经大致时间对齐
- 两条音频最好是单人声、少混响、少伴奏
- bad 和 good 的歌词/旋律结构应尽量一致
- 如果 good 比 bad 高或低一个八度，需要通过 `--reference_transpose` 调整

---

##  2. 输出文件

运行后会在 `out_dir` 中生成：

```text
corrected_bad_fully_realtime.wav
compare_before_left_after_right.wav
compare_good_left_corrected_right.wav
realtime_control_debug.csv
```

### `corrected_bad_fully_realtime.wav`

最终实时修正后的 bad vocal。

### `compare_before_left_after_right.wav`

立体声对比文件：

```text
左声道：原始 bad vocal
右声道：修正后 bad vocal
```

注意：为了对齐实时 pitch shifter 的内部延迟，脚本会自动给原始 bad vocal 补上对应延迟。

### `compare_good_left_corrected_right.wav`

立体声对比文件：

```text
左声道：good reference vocal
右声道：修正后 bad vocal
```

### `realtime_control_debug.csv`

实时控制调试表，包含每个 F0 控制帧的信息：

```text
time,bad_midi,good_ref_midi,desired_shift_cents,smoothed_shift_cents,action,note
```

可用于检查：

- bad F0 是否被正确检测
- good reference 是否被正确读取
- 实时 shift 是否过大
- note 状态是否频繁跳变
- 当前修音动作是 reference correction 还是 self correction

---

##  3. Python API 用法

除了命令行，也可以把它作为实时模块使用。

```python
import soundfile as sf
from fully_realtime_pitch_corrector import RTConfig, FullyRealtimePitchCorrector

cfg = RTConfig(
    sr=44100,
    chunk_size=512,
    hop_length=512,
    frame_length=2048,
    reference_transpose_semitones=-11.0,
)

rt = FullyRealtimePitchCorrector(cfg)

bad, sr = sf.read("bad.wav", dtype="float32")
good, _ = sf.read("good.wav", dtype="float32")

outputs = []
for start in range(0, len(bad), cfg.chunk_size):
    end = start + cfg.chunk_size
    bad_chunk = bad[start:end]
    good_chunk = good[start:end]
    out_chunk = rt.process_chunk(bad_chunk, good_chunk)
    outputs.append(out_chunk)

outputs.append(rt.flush())
corrected = np.concatenate(outputs)
sf.write("corrected.wav", corrected, cfg.sr)
```

核心接口：

```python
out_chunk = rt.process_chunk(bad_chunk, good_chunk)
tail = rt.flush()
```

其中：

- `process_chunk()`：实时处理当前输入块，并立即返回输出块
- `flush()`：输入结束后，把 delay-line pitch shifter 内部尚未输出的延迟尾巴吐出来

---


##  4. 主要参数解释

参数集中在 `RTConfig` 中。

### 采样与分块

```python
sr = 44100
chunk_size = 512
hop_length = 512
frame_length = 2048
```

含义：

- `chunk_size`：每次输入输出的样本数
- `hop_length`：F0 控制更新间隔
- `frame_length`：每次 F0 分析使用的过去窗口长度

较小的 `chunk_size` / `hop_length` 会让响应更快，但 CPU 压力更高，F0 也可能更不稳定。

### 参考音高偏移

```python
reference_transpose_semitones = -11.0
```

该参数只作用于 good vocal 的参考 MIDI，不改变 good audio。

例如：

```text
good 比 bad 高接近一个八度：可以设为 -12
good 和 bad 同一音区：可以设为 0
good 比 bad 低接近一个八度：可以设为 +12
```

当前默认是 `-11.0`，延续前面版本中对参考音区的经验设置。

### F0 检测门限

```python
bad_rms_gate = 0.006
good_rms_gate = 0.004
min_bad_confidence = 0.35
min_good_confidence = 0.30
```

用于避免在静音、气声、噪声中误判音高。

如果检测不到音高，可以适当降低 gate 或 confidence；如果静音段乱跳，可以提高这些门限。

### note 状态跟踪

```python
note_change_threshold_semitones = 0.75
note_change_confirm_ms = 70.0
max_unvoiced_gap_ms = 80.0
history_ms = 450.0
```

含义：

- `note_change_threshold_semitones`：bad 当前音高偏离当前 note 多大时认为可能换音
- `note_change_confirm_ms`：新音高持续多久才确认换音
- `max_unvoiced_gap_ms`：短静音/辅音间隙内保持当前 note 状态
- `history_ms`：用多少过去帧估计当前 note center

### 修音力度

```python
normal_strength = 0.90
wrong_strength = 0.75
large_gap_strength = 0.35
absolute_max_shift_cents = 420.0
```

含义：

- 普通跑音：较强地拉向 good reference
- 明显错音：有限度拉向 reference
- 极大差异：只安全地往 reference 方向拉一点
- 任何情况下 shift 都不会超过 `absolute_max_shift_cents`

### 控制平滑

```python
shift_attack_ms = 35.0
shift_release_ms = 80.0
```

含义：

- attack：修音进入速度
- release：修音退出速度

release 较慢可以避免音符结尾突然跳回 dry pitch。

### 实时 pitch shifter

```python
shifter_min_delay_ms = 12.0
shifter_max_delay_ms = 55.0
shifter_base_delay_ms = 35.0
```

这些参数控制内部 delay-line pitch shifter 的读指针延迟范围。

更大的 delay 通常更稳定，但延迟更高；更小的 delay 响应更快，但更容易产生颗粒感或颤动。

---

##  5. 代码结构

### 工具函数

```python
clean_chunk()
rms()
soft_clip_limiter()
hz_to_midi()
midi_to_note()
load_mono()
```

负责音频清理、基础数学转换和文件读取。

### F0 检测

```python
causal_autocorr_f0()
```

使用过去窗口做 autocorrelation F0 估计，不使用未来帧。

### 实时控制器

```python
RealtimePitchController
```

负责：

- bad note 状态跟踪
- good reference MIDI 历史统计
- 计算 `desired_shift_cents`
- 平滑为 `smoothed_shift_cents`
- 写出 debug CSV

### 实时变调器

```python
RealtimeDelayLinePitchShifter
```

这是本版本实现完全实时的关键模块。

它维护一个 circular delay buffer，每输入一个 sample，就输出一个 sample。通过动态改变读指针 delay 来实现 pitch shift。

### 实时响度稳定

```python
RealtimeLeveler
```

根据 dry / wet 的实时能量包络做轻微增益稳定，避免修音后某些片段明显变小或变大。

### 主处理器

```python
FullyRealtimePitchCorrector
```

对外暴露：

```python
process_chunk()
flush()
save_debug_csv()
```

这是实际接入麦克风、音频流或文件模拟实时处理时最重要的类。

---

