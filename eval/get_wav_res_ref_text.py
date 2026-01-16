import sys
import os
import re
import json
import glob
from tqdm import tqdm

metalst = sys.argv[1]
wav_dir = sys.argv[2]
dataset_lst = sys.argv[3]
wav_res_ref_text = sys.argv[4]

f = open(metalst)
lines = f.readlines()
f.close()

dataset_items = []
# 获取数据集的基础路径（从jsonl文件所在目录向上三级）
dataset_lst_abs = os.path.abspath(dataset_lst)
dataset_base_path = os.path.dirname(os.path.dirname(os.path.dirname(dataset_lst_abs)))
with open(dataset_lst, "r") as f:
    for line in f:
        data = json.loads(line)
        dataset_items.append(
            {
                "audio": os.path.join(dataset_base_path, data["audio"]),
                "speaker": data.get("speaker", ""),
            }
        )


def _parse_sample_id_from_utt(utt: str, fallback: int) -> int:
    """
    Common patterns:
    - test_0 / test_12
    - 0 / 12
    - test_00012 (rare)
    """
    m = re.search(r"(\d+)$", utt)
    if not m:
        return fallback
    try:
        return int(m.group(1))
    except ValueError:
        return fallback


def _resolve_wav_path(wav_dir: str, utt: str, sample_id: int, speaker: str) -> str | None:
    """
    Prefer exact utt-based naming (e.g., test_0.wav) for backward compatibility.
    Otherwise, try patterns observed in this repo's inference outputs:
    - {sample_id}_{speaker}.wav
    - {sample_id}_*.wav  (robust to speaker name differences / escaping)
    """
    cand1 = os.path.join(wav_dir, utt + ".wav")
    if os.path.exists(cand1):
        return cand1

    if speaker:
        cand2 = os.path.join(wav_dir, f"{sample_id}_{speaker}.wav")
        if os.path.exists(cand2):
            return cand2

    # Fallback: match any "{id}_*.wav"
    matches = glob.glob(os.path.join(wav_dir, f"{sample_id}_*.wav"))
    if matches:
        matches.sort()
        return matches[0]
    return None


f_w = open(wav_res_ref_text, 'w')
for idx, line in tqdm(enumerate(lines)):
    assert len(line.strip().split('||')) == 2
    utt, infer_text = line.strip().split('||')
    infer_text = infer_text.replace("|", "")
    if utt.endswith(".wav"):
        utt = utt[:-4]

    sample_id = _parse_sample_id_from_utt(utt, fallback=idx)
    if 0 <= sample_id < len(dataset_items):
        item = dataset_items[sample_id]
    else:
        # Fallback to order alignment if id parsing fails
        item = dataset_items[idx]
    prompt_wav = os.path.abspath(item["audio"])
    speaker = item.get("speaker", "")

    wav_path = _resolve_wav_path(wav_dir, utt, sample_id=sample_id, speaker=speaker)
    if wav_path is None:
        continue

    out_line = '|'.join([wav_path, prompt_wav, infer_text])
    f_w.write(out_line + '\n')
f_w.close()
