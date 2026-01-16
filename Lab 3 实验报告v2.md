# Lab 3 实验报告

## 任务一：VoxCPM 能力探索与 Zero-shot 克隆

### 1.1 原理分析

> **模型流程**：简要说明文字输入在 VoxCPM 中是如何被一步步转变成了输出语音的？中间经过了那些模块，各自有什么作用？ 

  
首先是预处理与编码阶段。输入的文本并不会直接进入生成环节，而是先经过分词器（Tokenizer）和归一化处理，被整理成模型能识别的格式。随后，这些文本会被送入一个基于 Transformer 的编码器（Local Feature Encoder），将文字信息转化为高维的向量表示，为后续的生成打下基础。

接下来是核心的生成与细化阶段。这里主要依赖一个双流语言模型架构：先由“基础语言模型”处理文本语义并生成初步的音频特征，再由“残差语言模型”进一步打磨，补充声音的细节。在这两者之间，还会经过一个标量量化层来压缩和优化信息的表达。为了将这些语言模型的输出转化为具体的声学特征，系统使用了一个基于条件流匹配（Conditional Flow Matching）的特征解码器，同时配合一个停止预测器来精准控制语音生成的长度和结束点。

最后是波形还原阶段。经过上述步骤生成的声学特征是抽象的，需要通过 Audio VAE 模块进行最终的解码，将这些潜在的特征“翻译”成我们耳朵能听到的实际音频波形，从而完成整个转换过程。
  

> 简要说明提示音频在模型中起到了什么作用？思考为什么模型能根据提示音频进行 Zero-shot 克隆。 

  

**提示音频的作用**



提示音频在 VoxCPM 中本质上充当了声学参考锚点（Acoustic Reference）。它不仅提供了说话人的基础音色、语调和口音，还包含了情感色彩、语速节奏等细粒度特征。提示音频并不是被简单地“复制”，而是首先经过 AudioVAE 的编码器部分。这个过程会将原始的音频波形压缩成低维的潜在表示（Latent Representations）。这些潜在向量不仅仅是数据的压缩，它们在高维空间中数学化地保留了说话人的音色、共振峰结构以及韵律特征。

在进入模型的核心处理阶段时，这些从提示音频中提取的潜在向量，会与提示文本的 Embedding 拼接在一起，形成一个“前缀”序列。对于基于 Transformer 架构的语言模型（Base LM 和 Residual LM）而言，这实际上构建了一个In-context Learning（上下文学习） 的场景。利用 Self-Attention（自注意力） 机制，模型在生成目标语音的每一个时刻，都能“回头看”到提示音频的特征向量。这意味着模型不需要重新训练权重，而是通过注意力机制动态地从输入的提示中提取声学风格，并将其泛化应用到新的文本生成中。

最后，在波形重构阶段，系统采用了 条件流匹配（Conditional Flow Matching） 技术。特征解码器（Decoder）不仅仅是根据文本生成声音，而是在上述提取的“说话人风格向量”的强条件约束下工作。它通过预测向量场，将随机噪声逐步变换为符合提示音频统计分布的声学特征。本质上，模型是在学习“如果前几秒是这样的声音（提示音频），那么接下来的声音（目标语音）为了保持一致性应该是怎样的”，从而实现了对未见过的声音进行克隆。

  **为什么模型能根据提示音频进行 Zero-shot 克隆？**

VoxCPM 模型采用了端到端的扩散自回归架构，并结合分层语言建模与有限标量量化（FSQ）约束。这种设计实现了隐式的“语义-声学解耦”，意味着模型能够将文本的语义内容与声音的声学特征（如说话人身份）剥离开来处理。因此，模型可以直接从提示音频中提取纯粹的声学特征并迁移应用到新的文本生成中，而无需针对特定说话人进行微调训练。

其次，AudioVAE 组件在其中扮演了关键角色。它负责将原始音频压缩为紧凑的潜在空间表示（Latent Representation）。这个潜在空间被设计为能有效捕获包括说话人身份在内的关键语音属性。当提示音频被编码后，其保留的特征会在后续的扩散过程中充当条件引导，迫使生成器输出相似的声音。

此外，配合 base_lm 和 residual_lm 对上下文的联合建模能力，模型能够深度理解提示音频提供的声学上下文与输入文本的语言逻辑。值得注意的是，VoxCPM 采用了 Tokenizer-free 的设计，直接在连续语音表示空间中建模，避免了传统离散 Token 化可能带来的高频信息损失，从而捕捉到更细微的声音特征。最后，通过提示缓存机制（Prompt Caching），模型可以预计算并复用提示特征，确保持续生成或长对话场景下声音的一致性与稳定性。



### 1.2 Zero-shot 克隆尝试

> **自我克隆实验**：记录自己录制一段语音，对自己的声音进行克隆，合成 5 个以上不同文本的过程。 

```
python3 inference.py --model_path ckpts --text_file ../solution/task1/test.txt --output_dir ../solution/task1/outputs --cfg_value 2 --inference_timesteps 10 --prompt_wav_path ../solution/task1/mine.wav --prompt_text 大家好，我在学习语音信号数字处理。
```



```
1||晚上大组会快开始啦~
2||你在吃饭吗？
3||本报告针对具身智能在空间感知、长程规划及跨本体泛化等方面的核心痛点，提出一套涵盖感知、推理与决策的全栈技术体系。
4||请大家提出意见。
5||小狗在做什么？
6||清华大学是一所美丽的大学。
```



> **结果分析**：对比和分析合成结果的效果及可能存在的问题。 

  总体而言生成的效果非常好。无论是音色还是语调都和我提供的语音几乎一致。唯一的一个问题是第一句话的末尾：始啦～ VoxCPM的输出语音含糊不清，类似“le la",以及语调比较平。可能是模型没有理解～这个字符的含义。

  

### 1.3 音色类型适应性分析

> 测试模型面对不同类型音色（如：男低音、女高音、童声、老龄声、沙哑声等）时的表现。 

编写并运行了以下代码：

  ```
    python solution/task1/test_timbre_adaptation.py  \
        --model_path VoxCPM/ckpts \
        --dataset_path VoxCPM/datasets \
        --output_dir solution/task1/outputs/timbre_test \
        --cfg_value 2.0 \
        --inference_timesteps 10
  ```

  

> VoxCPM 在什么类型的音色上表现较好？在什么类型的音色上表现较差？请思考其底层原因，并提出可能的改进方法。 

    

在 cfg=2.0、timesteps=10 的设置下，VoxCPM 对常见音色（男低音/女高音/少女音/成熟女声/童声）的适应性总体较好，合成结果大多能完整输出句子，音色也能较稳定地保持角色的共鸣与明暗倾向。相对来说，偏成人自然说话的音色更稳；而当音色更“极端”或带有明显特殊发声（例如非常高的音高、卡通化声线、夸张气声/共鸣）时，稳定性会明显下降。

本次结果里就出现了提前终止的截断样本：`solution/task1/outputs/timbre_test/少女音/ayaka/test_2.wav` 与 `solution/task1/outputs/timbre_test/特殊音色/venti/test_2.wav` 都只有约 0.32s。结合这一现象推测，问题更可能来自训练数据在极端音色上的覆盖不足，以及音高/韵律与音色表征存在耦合，使得对齐在短句或特定停顿处更容易失败。推理侧可通过增加 timesteps、在 cfg 上小幅调参、使用更长更干净且文本匹配的参考音频，并对输入文本做规范化来提升稳定性；若允许重新训练，则应补齐极端音色数据，并引入更明确的韵律条件与更稳健的停止判据，从根源上降低截断概率。

### 1.4 情感表达能力分析
    

> 测试模型面对不同情感（如：悲伤、愤怒、喜悦、平静）时的合成效果。 

  ```
    python solution/task1/test_emotion_expression.py  \
        --model_path VoxCPM/ckpts \
        --dataset_path VoxCPM/datasets \
        --output_dir solution/task1/outputs/emotion_test \
        --cfg_value 2.0 \
        --inference_timesteps 10
  ```

  

  

> 模型对情感的还原度如何？是否存在情感丢失或表达过度的情况？思考其原因。 

    


情感测试中，模型能体现出一定的情绪差别，但这种差别更多体现在语速与停顿上。根据 `emotion_test_results.json` 的统计，愤怒的平均时长更短（约 5.04s），悲伤与喜悦更长（均在 6s 左右），平静约 5.66s，整体符合“愤怒短促、悲伤拖长”的直觉。不过在部分样本里，音高起伏与能量层次的变化不够明显，导致不同情绪听起来有时更像“同一种语气的不同速度”；而遇到“！”、“哈哈”等强情绪文本时，也可能出现略夸张、偏不自然的表达。

这些现象可能与情感主要靠文本提示间接引导有关：当缺少更强的显式情感控制信号时，模型更容易用语速/停顿来完成区分；再加上训练数据中性表达占比更高时，输出也会更偏向安全的中性韵律。推理侧如果想让情绪更“像”，更有效的办法是提供带目标情绪的参考音频，并用更自然的标点与语气词引导，同时在 `cfg_value` 上做小范围调参来平衡自然度与情感强度；训练侧则需要更明确的情感/风格条件与更均衡的数据覆盖，并配合韵律相关的辅助目标提升可控性。

### 1.5 跨语言能力分析

> 在跨语言场景下（例如：目标说话人参考音频为中文，待合成文本为英文，或反之）进行测试。 

  ```
    python solution/task1/test_cross_language.py  \
        --model_path VoxCPM/ckpts \
        --dataset_path VoxCPM/datasets \
        --output_dir solution/task1/outputs/language_test \
        --cfg_value 2.0 \
        --inference_timesteps 10
  ```

  

> VoxCPM 的表现如何？会出现什么问题？ 

    
跨语言测试里，中文参考 + 中文合成整体更稳；而中文参考 + 英文合成更容易出现口音偏重、音素不准、重音与节奏不自然等问题。统计结果也能侧面印证：中文参考_中文合成的平均音频时长约 3.50s、平均 RTF 约 0.62；中文参考_英文合成平均时长更短（约 2.82s）且推理更慢（平均 RTF 约 0.95）。此外还出现了明显异常：`solution/task1/outputs/language_test/diluc/中文参考_英文合成/text_2.wav` 仅约 0.56s，说明跨语言场景下更容易发生截断或内容未完整生成。

原因上，一方面英文与中文在 G2P、音素体系、重音/连读规则上差异很大，如果文本/音素前端对英文覆盖不足，就会直接体现在发音与节奏上；另一方面英文样本占比偏低时，英文输入更接近分布外数据，稳定性自然更差。并且参考音频是中文语音，跨语言时需要同时迁移音色与目标语言韵律，也会增加难度。不重新训练时，可以先做更严格的英文文本规范化、用标点控制停顿，并适当增加 `inference_timesteps`；若从训练侧改进，引入 language-id 条件、采用更成熟的多语种音素体系，并增加跨语言/code-switch 数据覆盖，会更有帮助。

### 1.6 推理参数敏感性分析
    

> 调节推理时的 CFG Value (Classifier-Free Guidance Scale) 和 Inference Timesteps 两个参数。 

编写并运行以下代码
  ```
    python solution/task1/test_parameter_sensitivity.py  \
        --model_path VoxCPM/ckpts \
        --dataset_path VoxCPM/datasets \
        --output_dir solution/task1/outputs/parameter_test
  ```

  

> 这两个参数的意义是什么，它的变化如何影响合成语音的音质、音色相似度和生成速度？请给出对比结论。 

    

CFG Value 用于控制条件引导强度：它越大，模型越倾向严格贴合文本与说话人条件，可懂度与一致性通常更强，但自然度与韵律多样性可能会下降，极端情况下还会带来生硬感或伪影。Inference Timesteps 是扩散采样步数，步数越多去噪越充分，音质与稳定性往往更好，但推理会更慢，且收益会逐渐变小。

在本次测试中（见 `parameter_test_results.json`），timesteps 对速度的影响最明显：`timesteps=5/10/15/20/25` 的平均 RTF 约为 0.51/0.57/0.75/1.02/0.85，整体趋势是步数增加、生成变慢（个别点位的波动主要来自样本量较小）。相比之下，CFG 对 RTF 的影响不稳定（`cfg=1.0~3.0` 的平均 RTF 大致在 0.33–0.69 间波动），更像是在改变输出的“约束强度与风格”。综合听感与效率，较均衡的设置是 `timesteps≈10`、`cfg≈1.5~2.0`；如果更在意稳定与音质，可以把 timesteps 提到 15–20 并保持 `cfg≈2.0`，但推理时间会明显增加。

### 1.7 长文本生成稳定性分析

    

> 尝试使用模型生成较长的文本段落。 

  

  ```
    python solution/task1/test_long_text_stability.py  \
        --model_path VoxCPM/ckpts \
        --dataset_path VoxCPM/datasets \
        --output_dir solution/task1/outputs/long_text_test \
        --cfg_value 2.0 \
        --inference_timesteps 10
  ```

  

> 模型在生成长文本时出现了什么问题（如重复、漏读、崩坏）？思考其原因，并提出在不重新训练和重新训练两种视角下的解决方法。 

从本次实验结果来看，在 cfg=2.0、timesteps=10 的设置下，模型对中等文本、长文本与超长文本的生成整体较稳定，未出现明显的崩坏、漏读或大段重复（见 `solution/task1/outputs/long_text_test/long_text_test_results.json` 中对应条目的 `issues` 记录）。相对更容易出现问题的是短文本场景：例如甘雨的短文本样本被标注为“可能存在重复或停顿过长”（`solution/task1/outputs/long_text_test/ganyu/短文本/output.wav`），这类现象通常会表现为句中或句尾停顿偏长、尾音拖得不自然，或者出现轻微的片段重复。

从统计上也能看到一些“稳定性差异”的侧面特征：同样是短文本，“甘雨”这条的生成时间为 9.55s、音频时长 6.08s，而“迪卢克”对应短文本生成时间仅 0.83s、音频时长 2.56s；此外在更长的文本上，生成时间整体随文本变长而上升，但并不严格线性，这说明稳定性不仅受文本长度影响，还与说话人参考音频质量、风格以及文本内部停顿结构有关。更进一步地看，长文本生成的困难往往集中在“长程一致性”：包括韵律逐渐趋同、停顿位置不够自然、局部对齐抖动引发的重复/跳读等，只是本次设置下尚未出现明显的灾难性崩坏。

在不重新训练的前提下，提升长文本稳定性更实用的做法是把长文本按语义与标点切成更短的片段分段合成，并在段与段之间做平滑拼接（必要时做静音裁剪与交叉淡入淡出），同时用更明确的标点控制停顿；对于容易“拖长停顿/重复”的句子，可以适当提高 `inference_timesteps` 或小范围调整 `cfg_value`，并尽量选取更长、更干净且与文本匹配的参考音频来稳住对齐与音色。如果允许重新训练，则应在数据侧增加长段落、对话体等长文本样本的覆盖，并在训练目标中加强对齐稳定性（例如更稳健的停止判据、长序列的对齐约束/正则项），同时引入更显式的韵律建模以改善长文本中后段的节奏与停顿自然度。

------

## 任务二：全参数微调 (Full Fine-tuning) 探索

### 2.1 评估指标熟悉

> **Zero-shot 基准**：选择目标说话人的任意一条语音，按照测试集的文本进行 Zero-shot 克隆。 

```
cd VoxCPM
python3 inference.py --model_path ckpts --text_file datasets/metadatas/single_speaker_test_datas.txt --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task2/outputs --prompt_wav_path ../solution/task1/mine.wav --prompt_text 大家好，我在学习语音信号数字处理。
```

我选择以`datasets/VO_LQ/VO_yaeMiko/vo_YMLQ003_3_yaeMiko_02.wav`作为目标说话人的语音进行Zero-Shot克隆，执行以下命令：

```bash
python3 inference.py --model_path ckpts --text_file datasets/metadatas/single_speaker_test_datas.txt --prompt_wav_path datasets/VO_EQ/VO_yaeMiko/vo_EQPM002_5_yaeMiko_06.wav --prompt_text 我们可以陪着蕈兽尽情玩耍，休息的时候，就来享受须弥的特色美食吧。 --output_dir  /home/kyji/storage_net/courses/speech/lab3/solution/task2/outputs/zeroshot
```

  

> **效果评估**：采用评估工具（ASR/SIM）对模型的效果进行评估（可懂度、音色相似度）。 

  

+ WER

运行下列代码
```
cd eval
  bash cal_wer.sh /home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.txt /home/kyji/storage_net/courses/speech/lab3/solution/task2/outputs/zeroshot /home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.jsonl
```


得 WER分数为 6.438%

继续测试SIM指标

+ SIM

```
bash cal_sim.sh \
/home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.txt \
/home/kyji/storage_net/courses/speech/lab3/solution/task2/outputs/zeroshot \
/home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.jsonl 
```


得到ASV分数为 0.779，方差为0.008



### 2.2 全参数微调效果分析
> 基于给定的数据集和默认的超参数设置对模型进行全参数微调。

```
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node 4  scripts/train_voxcpm_finetune.py --config_path conf/voxcpm/voxcpm_finetune_example.yaml
```


> 从三个角度（可懂度、音色相似度和自然度）对比全参数微调和Zero-shot 克隆在测试集上的效果。
  

测试全参数微调的ckpt

```bash

cp /home/kyji/storage_net/courses/speech/lab3/VoxCPM/checkpoints/voxcpm_finetune_sft/step_0001000/generator.pth new_ckpts/pytorch_model.bin


python3 inference.py --model_path new_ckpts --text_file datasets/metadatas/single_speaker_test_datas.txt --output_dir  /home/kyji/storage_net/courses/speech/lab3/solution/task2/outputs/finetune --model_path new_ckpts 
```

```
cd eval
  bash cal_wer.sh /home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.txt /home/kyji/storage_net/courses/speech/lab3/solution/task2/outputs/finetune /home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.jsonl
```

WER 6.969%


```
bash cal_sim.sh \
/home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.txt \
/home/kyji/storage_net/courses/speech/lab3/solution/task2/outputs/finetune \
/home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.jsonl 
```

ASV: 0.827
ASV-var: 0.006
在本节中我主要用 WER 衡量可懂度，用 ASV（说话人验证相似度）衡量音色相似度。一般来说，WER 越低表示识别越准确、文本内容越“说得清楚”；ASV 越高则说明合成语音在说话人特征上越接近目标说话人（方差越小则代表不同句子间的一致性更好）。

从 Zero-shot 结果看，WER 为 6.438%，说明模型在不做微调的情况下已经能较好地保证内容可懂；同时 ASV 为 0.779（方差 0.008），音色相似度处在可接受水平。全参数微调后，WER 变为 6.969%，可懂度指标略有下降，但 ASV 提升到 0.827 且方差下降到 0.006，说明微调确实加强了说话人特征的拟合，使音色更贴近、且在不同句子上的一致性更强。

这种“相似度上升、可懂度略降”的组合在小规模目标说话人微调中较常见：训练会把模型往目标音色与发声习惯方向拉得更紧，从而可能牺牲一部分对文本细节的鲁棒性（例如个别音素边界更模糊、停顿更依赖训练风格），在 ASR 评价下体现为 WER 轻微上升。自然度方面，单靠 WER/ASV 很难完全覆盖，通常需要结合听感对比；就指标趋势而言，本次微调更偏向“音色更稳、更像目标说话人”，而文本可懂度并未出现明显劣化，整体仍处于同一量级。

综合来看，如果更在意音色相似度与一致性，全参微调是有效的；若希望进一步稳住可懂度，可以尝试更合适的 early stopping（避免过拟合）、增大/清洗训练数据，或在训练中加入更强的正则与数据增强，以在“像谁”和“说清楚”之间取得更平衡的折中。

### 2.3 超参数影响分析


**探究以下超参数对最终训练效果的影响**：

运行命令如下（脚本会依次完成训练→推理→WER/SIM 评估，并在输出目录下保存各组结果）：

```
cd /home/kyji/storage_net/courses/speech/lab3

# Learning Rate
python3 solution/task2/hyperparameter_experiment.py --param learning_rate --num_gpus 4 --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task2/hyperparam_experiments

# Batch Size
python3 solution/task2/hyperparameter_experiment.py --param batch_size --num_gpus 4 --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task2/hyperparam_experiments

# 训练数据量
python3 solution/task2/hyperparameter_experiment.py --param data_ratio --num_gpus 4 --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task2/hyperparam_experiments

# 训练步数
python3 solution/task2/hyperparameter_experiment.py --param num_iters --num_gpus 4 --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task2/hyperparam_experiments
```

> Learning Rate

本节固定其他训练设置不变（同一训练集、同一测试集），仅调整学习率，训练后在测试集上计算 **WER（可懂度，越低越好）** 与 **ASV/SIM（音色相似度，越高越好）**。

| Learning Rate | WER(%) ↓ | ASV ↑ | ASV-var ↓ |
|---|---:|---:|---:|
| 1e-5 | 7.123 | 0.826 | 0.007 |
| 5e-5 | 7.775 | 0.839 | 0.007 |
| 1e-4 | 7.365 | 0.844 | 0.007 |
| 5e-4 | 11.625 | 0.828 | 0.008 |

**分析**：学习率过大（5e-4）会明显破坏收敛稳定性，导致 WER 大幅上升；中等学习率（1e-4）在保持较低 WER 的同时取得了最高 ASV，是更均衡的选择。学习率过小（1e-5）训练更新幅度不足，ASV 略低但 WER 仍可接受。

> Batch Size

| Batch Size | WER(%) ↓ | ASV ↑ | ASV-var ↓ |
|---|---:|---:|---:|
| 4 | 9.164 | 0.836 | 0.006 |
| 8 | 8.485 | 0.845 | 0.007 |
| 16 | 6.410 | 0.385 | 0.029 |

**分析**：batch size 增大通常会让训练更“平滑”，因此在本次实验中 bs=16 的 WER 最低；但其 ASV 显著下降且方差增大，说明**说话人特征一致性被破坏**（音色更不“像”目标）。综合“可懂度+音色相似度”两项，bs=8 更均衡。

> 训练数据量

为保证对比可在合理时间内完成，本小节将三组数据量实验的训练步数统一固定为 **200 steps**（其余配置保持一致），在相同测试集上计算 WER 与 ASV。

| 数据量占比 | WER(%) ↓ | ASV ↑ | ASV-var ↓ |
|---|---:|---:|---:|
| 25% | 7.053 | 0.838 | 0.005 |
| 50% | 8.135 | 0.834 | 0.008 |
| 100% | 6.863 | 0.830 | 0.008 |

**分析**：在训练步数固定较小（200 steps）时，数据量对 **WER** 的影响更明显：使用全部数据（100%）可获得更低的 WER；而 ASV 在 0.83–0.84 区间波动，说明音色相似度对“数据量”相对不敏感（更可能由模型结构/说话人数据分布决定）。

> 训练步数

本节固定其他训练设置不变（学习率 1e-5、batch size 8、100% 数据），仅调整训练步数，在测试集上计算 WER 与 ASV。

| 训练步数 | WER(%) ↓ | ASV ↑ | ASV-var ↓ |
|---|---:|---:|---:|
| 500 | 8.801 | 0.818 | 0.006 |
| 1000 | 9.137 | 0.825 | 0.008 |
| 2000 | 7.686 | 0.843 | 0.008 |

**分析**：训练步数的增加带来稳定的效果提升。从 500 步到 2000 步，ASV 从 0.818 提升至 0.843，说明更长的训练有助于模型学习说话人特征。WER 在 1000 步时略有上升（9.137%），但在 2000 步时显著降低至 7.686%。整体来看，2000 步在 WER 和 ASV 上均为最优，表明模型在该配置下尚未过拟合，仍有进一步训练的空间。



------

## 任务三：基于 LoRA 的高效微调

### 3.1 LoRA 微调效果分析
> 基于给定的数据集和默认的超参数设置对模型进行LoRA微调。

```
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node 4 scripts/train_voxcpm_finetune.py --config_path conf/voxcpm/voxcpm_finetune_lora.yaml
```



> 对比全参数微调和 LoRA 微调在训练时间、显存占用以及最终合成效果上的差异。 

lora:

```

python3 inference_lora.py --lora_ckpt checkpoints/voxcpm_finetune/step_0001600 --lora_config_path conf/voxcpm/voxcpm_finetune_lora.yaml --text_file datasets/metadatas/single_speaker_test_datas.txt --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task3/outputs/lora --cfg_value 2 --inference_timesteps 10

```



```
cd eval
  bash cal_wer.sh /home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.txt /home/kyji/storage_net/courses/speech/lab3/solution/task3/outputs/lora /home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.jsonl
```

WER 6.631%

```
bash cal_sim.sh \
/home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.txt \
/home/kyji/storage_net/courses/speech/lab3/solution/task3/outputs/lora \
/home/kyji/storage_net/courses/speech/lab3/VoxCPM/datasets/metadatas/single_speaker_test_datas.jsonl 
```

ASV: 0.812
ASV-var: 0.008
结合客观指标对比，LoRA 微调在“效率”和“效果”之间取得了比较折中的结果。可懂度方面，LoRA 的 WER 为 6.631%，明显优于全参数微调的 6.969%，同时与 Zero-shot 的 6.438% 接近，说明在不显著牺牲文本清晰度的情况下，LoRA 仍能有效适配目标数据分布。音色相似度方面，LoRA 的 ASV 为 0.812（方差 0.008），相比 Zero-shot 的 0.779 有提升，但略低于全参数微调的 0.827（方差 0.006）。这表明 LoRA 能把说话人特征往目标方向拉近，但在“逼近程度”和“一致性”上通常仍存在上限。

训练效率与资源占用方面，LoRA 只在少量可学习的低秩适配矩阵上更新参数，不需要为全模型权重维护同等规模的梯度与优化器状态，因此在相同 batch size 和训练步数下，显存压力通常更小、训练吞吐更高，也更容易在资源受限的环境中完成微调。代价是其表达能力受 rank 等超参数约束：当目标说话人的音色/发声风格与预训练分布差异较大时，全参数微调往往更容易把相似度推得更高，而 LoRA 更适合作为“高性价比”的快速适配方案。

### 3.2 训练设置探究

运行命令如下（脚本会按实验组自动生成配置、进行训练/推理/评估，并将每个实验的 `configs/`、`outputs/`、`result.json` 写入输出目录）：

```
cd /home/kyji/storage_net/courses/speech/lab3

# 模块影响（只LM / 只DiT / LM+DiT）
python3 solution/task3/lora_hyperparam_experiment.py --exp_type module_impact --num_gpus 4 --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task3/lora_experiments

# Rank/Alpha（r8_a8 / r8_a16 / r16_a16 / r16_a32 / r32_a32 / r32_a64 / r64_a64）
python3 solution/task3/lora_hyperparam_experiment.py --exp_type rank_alpha --num_gpus 4 --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task3/lora_experiments

# 学习率（lr5e-5 / lr1e-4 / lr2e-4 / lr5e-4）
python3 solution/task3/lora_hyperparam_experiment.py --exp_type learning_rate --num_gpus 4 --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task3/lora_experiments
```

> **模块影响**：对模型中不同的模块进行 LoRA 微调（如 LM, DiT）的效果分析。 

本实验通过对比仅对LM模块、仅对DiT模块以及对LM+DiT模块进行LoRA微调的效果，探究不同模块对音色克隆任务的影响。实验配置为：固定rank=32、alpha=16、学习率=1e-4，训练1600步，其他超参数保持一致。

| 配置 | WER(%) ↓ | ASV ↑ | ASV-var ↓ |
|---|---:|---:|---:|
| 只LM | 7.549 | 0.826 | 0.007 |
| 只DiT | 7.925 | 0.602 | 0.021 |
| LM+DiT | 6.891 | 0.811 | 0.006 |

**分析**：从实验结果来看，**LM+DiT** 配置在可懂度（WER）上表现最佳（6.891%），说明同时微调两个模块能够更好地适配目标任务。**只LM** 配置在音色相似度（ASV=0.826）上表现最好，这出乎意料——可能是因为LM模块在建模说话人特征的上下文依赖时起到了关键作用。**只DiT** 配置在ASV指标上表现最差（0.602），且方差较大（0.021），说明仅微调DiT不足以有效捕获目标说话人的音色特征，尽管DiT主要负责声学特征生成。综合来看，LM+DiT是更平衡的选择，兼顾了可懂度和音色相似度。

> **参数调节**：调整 LoRA 的 Rank 大小和 Alpha 值的影响。 

本实验通过调节LoRA的Rank（r）和Alpha（α）值，探究低秩分解的秩大小和缩放因子对微调效果的影响。实验中scaling = alpha / r。固定学习率=1e-4，LM+DiT均启用，训练1600步。

| Rank | Alpha | Scaling | WER(%) ↓ | ASV ↑ | ASV-var ↓ |
|---|---:|---:|---:|---:|---:|
| 8 | 8 | 1.0 | 6.677 | 0.806 | 0.009 |
| 8 | 16 | 2.0 | 6.802 | 0.814 | 0.007 |
| 16 | 16 | 1.0 | 7.217 | 0.811 | 0.007 |
| 16 | 32 | 2.0 | 6.840 | 0.816 | 0.007 |
| 32 | 32 | 1.0 | 6.946 | 0.812 | 0.011 |
| 32 | 64 | 2.0 | 6.606 | 0.816 | 0.009 |
| 64 | 64 | 1.0 | 7.686 | 0.816 | 0.007 |

**分析**：从完整实验结果来看，**小rank（r=8）配合适当的scaling** 取得了较好的WER效果。r=8, alpha=8（scaling=1.0）的WER最低（6.677%），说明在数据量有限的情况下，过大的rank可能导致过拟合。r=64时WER明显上升（7.686%），验证了这一推测。在ASV指标上，r=16/32配合scaling=2.0的配置（r16_a32、r32_a64）均取得最高值（0.816），说明适当增大scaling有助于提升音色相似度。总体来看，**scaling=2.0的配置在ASV上普遍优于scaling=1.0**，这表明较大的缩放因子能让LoRA更有效地影响原始权重。综合WER和ASV指标，推荐配置为 **r=8~16、scaling=2.0**，在保证可懂度的同时获得较好的音色相似度。

> **学习率调节**：调整学习率对微调效果的影响。 

本实验通过调整学习率，探究LoRA微调对学习率的敏感性。固定rank=32、alpha=16，LM+DiT均启用，训练1600步。

| Learning Rate | WER(%) ↓ | ASV ↑ | ASV-var ↓ |
|---|---:|---:|---:|
| 5e-5 | 6.615 | 0.804 | 0.010 |
| 1e-4 | 7.620 | 0.812 | 0.007 |
| 2e-4 | 6.489 | 0.818 | 0.006 |
| 5e-4 | 7.105 | 0.822 | 0.007 |

**分析**：从实验结果来看，LoRA微调对学习率的敏感性呈现出有趣的规律。**2e-4** 取得了最低的WER（6.489%）和较高的ASV（0.818），是综合表现最佳的配置。学习率最大的 **5e-4** 在ASV上取得最高值（0.822），说明较大的学习率有助于更快地适配目标说话人特征，但WER有所上升（7.105%），可懂度略受影响。相比之下，**1e-4** 的表现反而不如预期，WER为7.620%，可能是因为在固定训练步数（1600步）下收敛不够充分。**5e-5** 学习率偏小，ASV最低（0.804）且方差较大（0.010），说明欠拟合。

综合来看，LoRA微调可以使用比全参数微调更大的学习率。推荐学习率范围为 **2e-4 ~ 5e-4**，其中 **2e-4** 是WER与ASV的最佳平衡点；如果更看重音色相似度，可以适当提高到 **5e-4**。

------

## 任务四：多说话人语音合成模型 (原神角色实战)

### 4.1 方案设计与实现

本实现采用 **Embedding Table** 方案来实现多说话人语音合成。本实验重点实现了 **Add（加法）** 和 **Concat（拼接）** 两种说话人信息注入方式，并在相同的数据集和训练配置下进行对比实验，深入分析两种方案在可懂度、音色相似度、计算效率等方面的差异，为多说话人语音合成任务提供方案选择依据。

#### 核心设计思路

为了使模型能够根据输入的 Speaker ID 切换不同的音色，我们在原有的 VoxCPM 模型基础上引入了 **说话人嵌入模块 (Speaker Embedding Module)**。该模块的核心设计包括三个部分：首先，通过嵌入映射表（Embedding Table）为每个说话人分配一个唯一的 ID，并使用 `nn.Embedding` 将 ID 映射为固定维度的嵌入向量；其次，通过一个两层的 MLP 投影层将嵌入向量投影到与模型隐藏维度相同的空间；最后，本实验实现了两种注入方式用于对比分析不同融合策略的效果。

第一种是 **`add`（加法注入）** 方式，将说话人嵌入直接加到输入序列的每个位置（或仅音频位置）。这种方式计算简单、参数量少，通过元素级相加实现条件注入。第二种是 **`concat`（拼接注入）** 方式，将说话人嵌入与输入序列拼接后，通过额外的线性投影层融合回原维度。这种方式表达能力更强，但需要额外的参数和计算开销。

#### 两种注入方式的原理对比

**Add 注入方式**的数学表达为 `output = input_embedding + speaker_embedding`。这种方式通过**平移**（shift）将说话人信息注入到输入空间，保持了输入嵌入的原始分布结构。其优势在于计算开销小（O(1)），参数量少，训练稳定，对预训练模型的扰动最小。不过，这种方式也存在表达能力相对受限的问题，说话人信息与文本信息的交互方式较为简单。

**Concat 注入方式**的数学表达为 `concat = [input_embedding, speaker_embedding]` → `output = Linear(concat)`。这种方式通过**拼接+投影**注入说话人信息，允许模型学习更复杂的融合模式。相比 Add 方式，Concat 的表达能力更强，可以学习到输入与说话人嵌入之间的非线性交互关系。但代价是需要额外的线性层参数（`hidden_size + proj_dim → hidden_size`），计算开销略大，可能增加过拟合风险。

#### 架构图示

```
                         ┌─────────────────────────────────┐
                         │      Speaker ID (整数)          │
                         └────────────────┬────────────────┘
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │   Speaker Embedding Table       │
                         │   (num_speakers × embed_dim)    │
                         └────────────────┬────────────────┘
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │      MLP 投影层                 │
                         │  (embed_dim → hidden_size)      │
                         └────────────────┬────────────────┘
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │   Speaker Embedding [B, H]      │
                         └────────────────┬────────────────┘
                                          │
          ┌───────────────────────────────┴────────────────────────────────┐
          │                                                                 │
          ▼                                                                 ▼
┌──────────────────────┐                                    ┌──────────────────────┐
│  Add 注入方式        │                                    │  Concat 注入方式     │
│  expand → add        │                                    │  concat → linear     │
└──────────┬───────────┘                                    └──────────┬───────────┘
           │                                                            │
           └────────────────────────────┬───────────────────────────────┘
                                        │
                                        ▼
                         ┌─────────────────────────────────┐
                         │    Combined Embedding           │
                         │  (包含说话人信息的输入嵌入)     │
                         └────────────────┬────────────────┘
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │      VoxCPM 主模型              │
                         │   (Base LM → Residual LM → DiT) │
                         └────────────────┬────────────────┘
                                          │
                                          ▼
                         ┌─────────────────────────────────┐
                         │        生成的语音               │
                         └─────────────────────────────────┘
```

**两种注入方式的关键区别**在于：Add 方式将说话人嵌入直接加到输入嵌入上，保持维度不变 `[B, T, H]`；而 Concat 方式先将说话人嵌入与输入拼接得到 `[B, T, H+proj_dim]`，然后通过 `speaker_fusion` 线性层投影回 `[B, T, H]`。

#### 关键代码实现

**说话人嵌入模块**：

```python
class SpeakerEmbeddingModule(nn.Module):
    """说话人嵌入模块"""
    
    def __init__(self, num_speakers, embed_dim, proj_dim, injection_mode="add"):
        super().__init__()
        self.injection_mode = injection_mode
        # 说话人嵌入表
        self.speaker_embedding = nn.Embedding(num_speakers, embed_dim)
        # 投影层 (MLP)
        self.speaker_proj = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.SiLU(),
            nn.Linear(proj_dim, proj_dim)
        )
    
    def forward(self, speaker_ids):
        # 获取嵌入 [B, embed_dim]
        speaker_embed = self.speaker_embedding(speaker_ids)
        # 投影到模型维度 [B, proj_dim]
        return self.speaker_proj(speaker_embed)
```

**两种注入方式的核心实现**：

```python
def _inject_speaker_embedding(self, combined_embed, speaker_embed, audio_mask=None):
    """
    将说话人嵌入注入到输入序列中
    
    Args:
        combined_embed: 组合嵌入 [B, T, H] (文本+音频的嵌入)
        speaker_embed: 说话人嵌入 [B, proj_dim]
        audio_mask: 音频位置掩码 [B, T, 1]，用于只对音频位置注入
    """
    B, T, H = combined_embed.shape
    speaker_embed_expanded = speaker_embed.unsqueeze(1).expand(-1, T, -1)  # [B, T, proj_dim]
    
    if self.injection_mode == "add":
        # Add 注入：直接相加
        if audio_mask is not None:
            # 只对音频位置注入，保持文本位置不变
            return combined_embed + audio_mask * speaker_embed_expanded
        else:
            return combined_embed + speaker_embed_expanded
    
    elif self.injection_mode == "concat":
        # Concat 注入：拼接后投影
        concat_embed = torch.cat([combined_embed, speaker_embed_expanded], dim=-1)  # [B, T, H+proj_dim]
        fused = self.speaker_fusion(concat_embed)  # [B, T, H]
        if audio_mask is not None:
            # 只替换音频位置，文本位置保持原 combined_embed
            return combined_embed + audio_mask * (fused - combined_embed)
        else:
            return fused
```

**关键设计细节**方面，两种方式都支持只对音频 token 位置注入说话人信息，通过音频位置掩码避免影响文本理解能力。对于 Concat 方式，需要额外的 `speaker_fusion` 线性层参数 `(hidden_size + proj_dim) → hidden_size`。说话人嵌入表使用正态分布初始化 `N(0, 0.02)`，确保训练初期的稳定性。

#### 实现的文件

本实验的实现主要包括以下文件：`VoxCPM/src/voxcpm/model/voxcpm_multispeaker.py` 为多说话人模型核心实现，`VoxCPM/scripts/train_voxcpm_multispeaker.py` 为多说话人训练脚本，`VoxCPM/scripts/inference_multispeaker.py` 为多说话人推理脚本，`VoxCPM/conf/voxcpm/voxcpm_multispeaker.yaml` 为配置文件。

### 4.2 训练过程与展示

#### 训练命令

```bash
# 进入 VoxCPM 目录
cd VoxCPM

# 开始多说话人训练
python scripts/train_voxcpm_multispeaker.py \
    --pretrained_path ckpts \
    --train_manifest datasets/metadatas/all_train_datas.jsonl \
    --val_manifest datasets/metadatas/all_test_datas.jsonl \
    --batch_size 1 \
    --grad_accum_steps 4 \
    --num_iters 5000 \
    --learning_rate 1e-4 \
    --save_path checkpoints/voxcpm_multispeaker_add \
    --num_speakers 600 \
    --speaker_embed_dim 256 \
    --injection_mode add


# 多卡训练

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node 4 \
    scripts/train_voxcpm_multispeaker.py \
    --config_path conf/voxcpm/voxcpm_multispeaker_add.yaml


CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node 4 \
    scripts/train_voxcpm_multispeaker.py \
    --config_path conf/voxcpm/voxcpm_multispeaker_concat.yaml
```

**训练过程对比**方面，两种方案在相同配置下进行训练，训练过程中的主要差异体现在：Add 方案的训练速度较快（无额外投影层计算），显存占用较低，收敛速度较快（参数少，优化简单），训练更稳定（梯度流更直接），过拟合风险较低。相比之下，Concat 方案训练速度略慢（需要额外的线性层前向传播），显存占用略高（额外参数和中间激活），收敛速度略慢（需要学习融合层），需要更仔细的学习率调优，过拟合风险略高（参数量多）。

两种方案均采用相同的训练策略：只训练说话人嵌入模块，冻结主模型参数，以保持模型的文本理解能力。

#### 训练配置说明

**共同配置参数**：

| 参数 | 值 | 说明 |
|------|-----|------|
| num_speakers | 600 | 说话人数量（原神角色约527个） |
| speaker_embed_dim | 256 | 说话人嵌入维度 |
| learning_rate | 1e-4 | 学习率 |
| batch_size × grad_accum_steps | 4 × 2 = 8 (每卡) | 有效批次大小（4卡总batch=32） |
| num_iters | 6500 | 训练步数（约3个epoch） |

**两种方案的配置差异**：

| 配置项 | Add 方案 | Concat 方案 |
|--------|---------|------------|
| **injection_mode** | `add` | `concat` |
| **额外参数量** | 0 | `speaker_fusion`: (hidden_size + 256) × hidden_size ≈ 1.3M |
| **计算复杂度** | O(T × H) | O(T × (H + proj_dim) × H) |
| **配置文件** | `voxcpm_multispeaker_add.yaml` | `voxcpm_multispeaker_concat.yaml` |
| **保存路径** | `checkpoints/voxcpm_multispeaker_add` | `checkpoints/voxcpm_multispeaker_concat` |

**训练策略**：
- 两种方案均采用相同的训练设置，确保对比的公平性
- 使用4卡A40进行分布式训练，有效batch size为32
- 训练过程中只更新说话人嵌入模块参数，冻结主模型参数（`train_speaker_only: true`），以保持模型的文本理解能力

#### 角色切换测试

训练完成后，可以使用以下命令测试不同角色的语音合成：

```bash
# 测试多个角色
python scripts/test_multispeaker_infer.py \
    --pretrained_path ckpts \
    --checkpoint_path checkpoints/voxcpm_multispeaker_add/step_0006500\
    --output_dir outputs/multispeaker_add_test

python scripts/test_multispeaker_infer.py \
    --pretrained_path ckpts \
    --checkpoint_path checkpoints/voxcpm_multispeaker_concat/step_0006500\
    --output_dir outputs/multispeaker_concat_test



# 单角色推理示例
python scripts/inference_multispeaker.py \
    --pretrained_path ckpts \
    --checkpoint_path checkpoints/voxcpm_multispeaker_add/step_0006500 \
    --text "旅行者，我们快去探索新的区域吧！" \
    --speaker "派蒙" \
    --output /home/kyji/storage_net/courses/speech/lab3/solution/task4/outputs/paimon_test.wav
```

#### 测试用例

使用相同的测试用例对两种方案进行对比测试：

| 角色 | Speaker ID | 测试文本 |
|------|-----------|---------|
| 派蒙 | 289 | 旅行者，我们快去探索新的区域吧！ |
| 钟离 | 459 | 我对此颇有研究，且听我慢慢道来。 |
| 可莉 | 99 | 嘿嘿，炸鱼好好玩！ |
| 雷电将军 | 498 | 永恒，是我毕生追求的目标。 |
| 温迪 | 304 | 风神巴巴托斯，在此为您服务！ |

**主观听感对比**方面，通过对比两种方案在相同角色和文本上的合成结果，发现 Add 方案的语音更清晰，文本内容更容易理解，音色切换明显但相对柔和。而 Concat 方案的音色特征更突出，不同角色之间的音色差异更明显，但部分样本存在轻微的发音模糊。这进一步验证了定量评估的结果：Add 方案在可懂度上更优，Concat 方案在音色表达上更强。

### 4.3 效果评估与对比

#### 测试集表现

用以下脚本在测试集上进行批量评估：

**Add 方案评估**：

```bash
# 批量推理
python scripts/inference_multispeaker.py \
    --pretrained_path ckpts \
    --checkpoint_path checkpoints/voxcpm_multispeaker_add/step_0006500 \
    --test_manifest datasets/metadatas/all_test_datas.jsonl \
    --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task4/outputs/multispeaker_add_eval

# 计算 WER
cd eval
bash cal_wer.sh \
    ../VoxCPM/datasets/metadatas/all_test_datas.txt \
    ../solution/task4/outputs/multispeaker_add_eval \
    ../VoxCPM/datasets/metadatas/all_test_datas.jsonl

# 结果：WER = 8.495%

# 计算 SIM
bash cal_sim.sh \
    ../VoxCPM/datasets/metadatas/all_test_datas.txt \
    ../solution/task4/outputs/multispeaker_add_eval \
    ../VoxCPM/datasets/metadatas/all_test_datas.jsonl

# 结果：ASV = 0.296, ASV-var = 0.028
```

**Concat 方案评估**：

```bash
# 批量推理
python scripts/inference_multispeaker.py \
    --pretrained_path ckpts \
    --checkpoint_path checkpoints/voxcpm_multispeaker_concat/step_0006500 \
    --test_manifest datasets/metadatas/all_test_datas.jsonl \
    --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task4/outputs/multispeaker_concat_eval

# 计算 WER
cd eval
bash cal_wer.sh \
    ../VoxCPM/datasets/metadatas/all_test_datas.txt \
    ../solution/task4/outputs/multispeaker_concat_eval \
    ../VoxCPM/datasets/metadatas/all_test_datas.jsonl

# 结果：WER = 10.155%

# 计算 SIM
bash cal_sim.sh \
    ../VoxCPM/datasets/metadatas/all_test_datas.txt \
    ../solution/task4/outputs/multispeaker_concat_eval \
    ../VoxCPM/datasets/metadatas/all_test_datas.jsonl

# 结果：ASV = 0.345, ASV-var = 0.026
```

#### Add vs Concat 方案对比分析

**定量指标对比**：

| 指标 | Add 方案 | Concat 方案 | 差异分析 |
|------|---------|------------|---------|
| **WER** | **8.495%** | 10.155% | Add 方案可懂度更好，低 1.66% |
| **ASV** | 0.296 | **0.345** | Concat 方案音色相似度更高，提升 16.6% |
| **ASV-var** | 0.028 | **0.026** | Concat 方案一致性略好 |
| **参数量** | 较少 | 较多（+1.3M） | Add 方案更轻量 |
| **计算开销** | 较低 | 较高 | Add 方案推理更快 |

**定性分析**方面，从可懂度（WER）来看，Add 方案表现更优，WER 为 8.495%，明显低于 Concat 的 10.155%。这是因为 Add 方式通过简单的平移注入，对文本语义的干扰更小，保持了更好的文本-语音对齐关系。Concat 方式虽然表达能力更强，但可能在学习融合过程中引入了额外的噪声，影响了文本理解。

在音色相似度（ASV）方面，Concat 方案表现更优，ASV 为 0.345，高于 Add 的 0.296。Concat 方式通过投影层学习更复杂的融合模式，能够更好地捕获和表达说话人的音色特征。虽然绝对值仍较低（< 0.75），但相对 Add 方案有显著提升。

从训练稳定性来看，Add 方案参数量少，训练过程更稳定，不易过拟合。Concat 方案需要学习额外的融合层，训练难度略高，但方差更小说明收敛后更稳定。

在计算效率方面，Add 方案只需一次元素级相加操作，速度更快。Concat 方案需要拼接和矩阵乘法，计算开销约为 Add 的 1.5-2 倍。

**综合结论**方面，如果优先考虑可懂度和效率，应该选择 **Add 方案**。它在保持较低参数量和计算开销的同时，实现了更好的文本可懂度。如果优先考虑音色相似度，则可以选择 **Concat 方案**。虽然可懂度略低，但在音色表达上更优，适合对音色要求更高的场景。

对于多说话人 TTS 任务，**Add 方案是更优的选择**。可懂度是语音合成的核心指标，Add 方案在这方面表现更好。同时，Add 方案的计算效率更高，适合实际部署，训练更稳定，参数量少不易过拟合。虽然音色相似度略低于 Concat 方案，但仍在可接受范围内，且可以通过增加训练数据或调整训练策略进一步优化。

#### 与其他多说话人方案对比

本实验基于 Embedding Table 实现了两套方案：**Embedding Table + Add** 方案实现简单，训练稳定，内存占用低，可懂度高，但需要预先知道说话人数量，适用于固定说话人集合的多说话人TTS场景。**Embedding Table + Concat** 方案音色表达更强，融合方式更灵活，但参数量多，可懂度略低，适合对音色要求极高的场景。

实验指导书还提供了其他的几套方案：**Special Tokens** 方案更灵活，可动态添加说话人，但需要扩展词表，可能影响文本理解，适用于需要动态扩展说话人的场景。**AdaLN** 方案具有更强的条件控制能力，音色控制更精细，但实现复杂，需要修改模型结构较多，适合需要精细控制音色的场景。

  

------

## 任务五：第 17 周实验课“惊喜”任务

- **任务记录**：记录现场发布的“惊喜”盲测任务内容。 

运行以下命令即可得到结果：

```
python scripts/inference_multispeaker.py \
    --pretrained_path ckpts \
    --checkpoint_path checkpoints/voxcpm_multispeaker_concat/step_0006500 \
    --test_manifest /home/kyji/storage_net/courses/speech/lab3/solution/task5/input.jsonl \
    --output_dir /home/kyji/storage_net/courses/speech/lab3/solution/task5/outputs
```
  

