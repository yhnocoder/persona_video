# persona_video

把英文讲课视频配成中文：保留原视频时间轴，用克隆音色（Fish Audio Drama 3 4-bit，本地 mlx-audio 服务）重新配音，供自己本地看课。

讲座目录约定：`src/` 放原视频（`*.video.mp4`）、原音频（`*.m4a`）和可选的英文字幕；`ref_audio/` 放参考录音（`<名字>.wav` 和它的文字 `<名字>.txt`）；中间产物都在 `work/`，成品在 `out/`。

```bash
L=~/Courses/cs224n/lectures/lec02

# 0. 英文识别（带词级时间戳）
parakeet-mlx "$L/src/xxx.audio.m4a" --model mlx-community/parakeet-tdt-0.6b-v2 \
  --output-format json --output-dir $L/work/asr --output-template en
scripts/start_fish.sh                      # Fish 服务，127.0.0.1:8100

# 1. 分段：先导出句子，按语义选分段点写进 work/cuts.json（规范见 prompts/segment.md），再切
python3 -m pv.segment $L --sentences
python3 -m pv.segment $L --srt "$L/src/xxx.en-US.srt"

# 2. 翻译成配音稿 work/zh.json，规范见 prompts/translate.md
python3 -m pv.check $L                     # 检查标签，估算每段时长

# 3. 合成；评分不够好的段落换种子重录，留分最低的一条
python3 -m pv.synth $L --tts tts.v3
python3 -m pv.synth $L --tts tts.v3 --retake 5,10 --tries 3

# 4. 机器质检：Qwen3-ASR（oMLX，端口 11000）回听算字错率，查超长停顿
python3 -m pv.qa $L --tts tts.v3
python3 -m pv.qa $L --tts tts.v3 --rescore   # 改了评分之后：用已有的转写重算，分数写回 index.json

# 5. 按原时间轴拼接，输出 out/*.zh.mp4（中文音轨 + 原声音轨 + 中文字幕）
python3 -m pv.assemble $L --tts tts.v3 -v  # -v 列出每段的位置、间隔和速度
```

每一步都有缓存，只重做变了的段落。

评分只有一处：`pv/qa.py` 的 `judge()`，合成选条和质检用的是同一个结果，0 分表示换种子也得不到更好的。时长不再和目标比长短，而是把这一条单独按 `pv.assemble` 的做法放进原时间轴（同一个 `fit_take`）：补停顿、在 1.02 到 1.08 倍之间选速度之后，还超出段尾的秒数重罚，还差的秒数轻罚，往停顿里补的静音超过 3 秒的部分也扣分；讲者自己的长停顿照原样补，不算。再加上字错率和念出来的多余英文词（标签被读出来）。

## 已经定下来的做法

这些是靠耳朵一点点试出来的，改之前先想清楚。

**声音**

- 参考录音用两段真人录音拼成的一条（`jialan_both`），`pv/synth.py` 的 `REF`。
- 采样参数用模型默认值。
- 每段单独生成，不带“开头”或上一段做上文：试过，听不出区别，生成还慢一倍。

**分段**

- 按语义和句子切，每段一分钟左右，不按时长硬切。
- 学生提问、听众回答单独成段，在 `cuts.json` 里标 `"orig": true`：成品保留英文原声，只配中文字幕。

**稿子**（细则在 `prompts/translate.md`）

- 口语、保留讲者的犹豫和重说。
- 重复同一个词的地方用 `[emmm]`、`[breathe]` 或 `[clear throat]` 连接，不用逗号或 `[pause]`。
- 中英文混合的短语用 `<very fluent>` 包起来，必须是“中文 英文 中文”，英文不在开头或结尾。
- 感情标签每两三句一个。
- 长度以 `pv.check` 的估算为准，在原声时长的 0.93 到 1.02 倍之间；先保内容准确和口语感，再管时长。

**时间轴**（`pv/assemble.py`）

- 默认按 1.05 倍播放，单段在 1.02 到 1.08 倍之间浮动。1.10 倍听着偏快，而且会让段内停顿变拖。
- 段与段之间听到的间隔最短 1 秒，一般不超过 1.5 秒；讲者原本停得更久的地方保留原长。
- 生成的音频从不裁剪，只补静音或变速。缺的时间补在段内已有的停顿里。
- 单段可以比原视频早或晚两三秒，只要不是一直偏。

## 调试台

试文稿、标签和种子用的本地页面：

```bash
scripts/studio.sh        # 打开 http://127.0.0.1:8200
```

提交后立即返回，任务排队逐条生成；Fish 服务在第一次提交时自动启动并预热，也可以在页面上手动启停。历史记录和音频保存在 `studio/data/`。每条记录可以单独调播放速度、复制编号、设为“开头”。
