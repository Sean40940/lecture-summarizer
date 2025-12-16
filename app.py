import os
import tempfile
from datetime import datetime
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# 你的既有模組
from asr.transcribe import transcribe_to_jsonl
from asr.speaker_diarize import diarize_audio
from summarizer.summarize import load_segments, summarize_segments, render_markdown

load_dotenv()

st.set_page_config(page_title="Lecture Summarizer", page_icon="🎙️", layout="wide")
st.title("🎙️ 課堂錄音＋AI 總結器（含講者分離）")
st.caption("錄音 → 語音轉文字（ASR）→ 講者分離 → 校稿／AI 校潤 → 摘要 → 匯出")

# ================== 側邊欄設定 ==================
st.sidebar.header("設定")

# 法遵
consent_ok = st.sidebar.checkbox("我已取得授課者同意（必勾）", value=False)

# ASR 模型 & 裝置
model_size = st.sidebar.selectbox("Whisper 模型", ["tiny", "base", "small", "medium"], index=2)
device = st.sidebar.selectbox("裝置", ["auto", "cpu", "cuda"], index=2)


# 轉寫模式：標準 / 講者分離
mode = st.sidebar.radio(
    "ASR 模式",
    ["標準轉寫（較快）", "講者分離（WhisperX，多講者）"],
    index=0,
)

# OpenAI / offline 切換（預設 openai）
provider = st.sidebar.selectbox("摘要 Provider", ["openai", "offline"], index=0)

# OpenAI 金鑰（支援 .env 或臨時輸入）
st.sidebar.subheader("OpenAI 設定")
env_key = os.environ.get("OPENAI_API_KEY", "")
typed_key = st.sidebar.text_input(
    "OPENAI_API_KEY（可留空使用 .env）",
    value="",
    type="password",
    help="優先使用你在這裡輸入的金鑰；留空則使用 .env"
)
openai_model = st.sidebar.text_input("OPENAI_MODEL", value=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))

# 將側邊欄輸入套用到環境變數（只對本程序有效）
if typed_key.strip():
    os.environ["OPENAI_API_KEY"] = typed_key.strip()
if openai_model.strip():
    os.environ["OPENAI_MODEL"] = openai_model.strip()

key_ok = bool(os.environ.get("OPENAI_API_KEY", ""))
if provider == "openai" and not key_ok:
    st.sidebar.warning("未偵測到有效的 OPENAI_API_KEY。請在上方輸入，或於專案根目錄設定 .env。")

# WhisperX / pyannote 需要 HF token
hf_token = os.environ.get("HUGGINGFACE_TOKEN", "")
if mode == "講者分離（WhisperX，多講者）" and not hf_token:
    st.sidebar.warning("講者分離需要 HUGGINGFACE_TOKEN（HuggingFace token）。已在終端或 .env 設定即可。")

# 連線檢查（可選）
def check_openai():
    try:
        from openai import OpenAI
        client = OpenAI()
        _ = client.responses.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            input="ping"
        )
        return True, "✅ 連線成功（模型可用）"
    except Exception as e:
        return False, f"⚠️ 無法呼叫 OpenAI：{e}"

if provider == "openai":
    if st.sidebar.button("檢查 OpenAI 連線與額度"):
        ok, msg = check_openai()
        st.sidebar.info(msg if ok else msg)

st.sidebar.info("提示：CPU 先用 small；要更準確再試 medium（會較慢）")

# 課次識別
lesson_id = st.sidebar.text_input("Lesson ID", value=datetime.now().strftime("lesson_%Y%m%d_%H%M"))

# ================== 上傳音檔 ==================
st.subheader("1) 上傳音檔")
audio_file = st.file_uploader("支援 .wav / .m4a / .mp3（建議 .wav）", type=["wav", "m4a", "mp3"])

# 音檔暫存（避免每次重傳）
if audio_file:
    if (
        "audio_filename" not in st.session_state
        or st.session_state["audio_filename"] != audio_file.name
    ):
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{audio_file.name}") as tmp:
            tmp.write(audio_file.read())
            st.session_state["audio_tmp_path"] = tmp.name
            st.session_state["audio_filename"] = audio_file.name

# ================== 轉寫 & 摘要 ==================
col1, col2 = st.columns(2)

# --------- Helper: JSONL 讀寫 ---------
def _load_jsonl_to_df(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    cols = [c for c in ["start", "end", "speaker", "text"] if c in df.columns]
    return df[cols]

def _save_df_to_jsonl(df: pd.DataFrame, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for _, r in df.iterrows():
            obj = {k: r[k] for k in df.columns}
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

# --------- Helper: 多講者摘要（老師 vs 學生風格） ---------
def multi_speaker_summary(df: pd.DataFrame, model_name: str) -> str:
    """
    將含 speaker 欄位的 DataFrame 傳給 OpenAI，生成「老師發言」與「學生提問」風格摘要。
    """
    from openai import OpenAI
    client = OpenAI()

    # 把逐字稿簡化成 speaker + text 串接
    lines = []
    for _, row in df.iterrows():
        spk = str(row.get("speaker", "SPEAKER"))
        txt = str(row.get("text", ""))
        lines.append(f"{spk}: {txt}")
    transcript = "\n".join(lines)

    prompt = (
        "以下是課堂錄音逐字稿，包含多位講者（例如老師與學生）：\n\n"
        f"{transcript}\n\n"
        "請你根據內容，盡量判斷哪些發言是「老師講解」、哪些是「學生發問或回應」，"
        "並產出結構化摘要，格式如下：\n\n"
        "【老師講解重點】\n"
        "・...\n"
        "・...\n\n"
        "【學生提問與回饋】\n"
        "・...\n"
        "・...\n\n"
        "如果很難明確區分，就誠實說明，並盡量根據口氣與內容做合理推測。"
    )

    resp = client.responses.create(
        model=model_name,
        input=[
            {"role": "system", "content": "你是一位課堂記錄助理，擅長整理老師與學生的發言重點。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.output_text.strip()

# ================== 左側：ASR & 講者分離 ==================
with col1:
    st.subheader("2) 語音轉文字 (ASR)")
    do_asr = st.button(
        "開始轉寫（依側邊 ASR 模式）",
        type="primary",
        disabled=not (audio_file and consent_ok),
    )
    if not consent_ok:
        st.warning("請先勾選『我已取得授課者同意』")
    if audio_file and consent_ok and do_asr:
        if "audio_tmp_path" not in st.session_state:
            st.error("找不到暫存音檔，請重新上傳。")
        else:
            audio_path = st.session_state["audio_tmp_path"]
            with st.spinner("轉寫中，請稍候…"):
                try:
                    tmp_jsonl = os.path.join(
                        tempfile.gettempdir(),
                        f"{lesson_id}_{'diarized' if '講者分離' in mode else 'standard'}.jsonl",
                    )

                    if mode == "標準轉寫（較快）":
                        # 原本的 faster-whisper 轉寫
                        transcribe_to_jsonl(
                            audio_path=audio_path,
                            out_jsonl=tmp_jsonl,
                            model_size=model_size,
                            language=None,
                            beam_size=5,
                            vad_filter=True,
                            device=device,
                        )
                    else:
                        # WhisperX + pyannote 講者分離
                        diarize_audio(
                            audio_path=audio_path,
                            out_jsonl=tmp_jsonl,
                            model_size=model_size,
                            device="cuda",
                        )

                    st.success(f"轉寫完成！模式：{mode}")
                    st.session_state["jsonl_path"] = tmp_jsonl
                    # 每次重跑轉寫時，清掉之前的編輯狀態
                    st.session_state.pop("edited_jsonl_path", None)
                    st.session_state.pop("editor_df", None)
                except Exception as e:
                    st.error(f"轉寫失敗：{e}")

# ================== 右側：摘要 ==================
with col2:
    st.subheader("3) 生成摘要")
    btn_disabled = "jsonl_path" not in st.session_state or (provider == "openai" and not key_ok)
    do_sum = st.button("產生摘要（Markdown）", disabled=btn_disabled)

    if provider == "openai" and not key_ok:
        st.info("請先在側邊欄輸入 OPENAI_API_KEY 或設定 .env")

    if do_sum:
        with st.spinner("摘要生成中…"):
            try:
                jsonl_to_use = st.session_state.get(
                    "edited_jsonl_path", st.session_state.get("jsonl_path")
                )
                segs = load_segments(jsonl_to_use)
                md_body = summarize_segments(segs, provider=provider, model=openai_model)
                md_full = render_markdown(md_body, lesson_id=lesson_id)
                st.session_state["summary_md"] = md_full
                st.success("摘要完成！")
            except Exception as e:
                if "insufficient_quota" in str(e).lower():
                    st.error("摘要失敗：OpenAI 額度不足（insufficient_quota）。請更換有效金鑰或改用 offline 模式。")
                else:
                    st.error(f"摘要失敗：{e}")

    # 多講者摘要（僅在有 speaker 欄位且使用 OpenAI 時顯示）
    if (
        "jsonl_path" in st.session_state
        and provider == "openai"
        and key_ok
    ):
        try:
            df_tmp = _load_jsonl_to_df(st.session_state["jsonl_path"])
            if "speaker" in df_tmp.columns:
                st.markdown("### 3.1) 多講者摘要（老師 vs 學生風格）")
                if st.button("產生多講者摘要", key="multi_speaker_sum_btn"):
                    with st.spinner("多講者摘要生成中…"):
                        try:
                            ms_text = multi_speaker_summary(df_tmp, os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
                            st.markdown(ms_text)
                        except Exception as e:
                            st.error(f"多講者摘要失敗：{e}")
        except Exception:
            pass

# ================== 3.5) 逐字稿檢查／校正 ==================
st.subheader("3.5) 逐字稿檢查／校正")

if "jsonl_path" in st.session_state:
    df = _load_jsonl_to_df(st.session_state["jsonl_path"])
    st.caption("提示：直接點「text」欄位即可編輯。也可新增/刪除列。")
    edited = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        key="editor_df"
    )

    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_a:
        if st.button("💾 儲存為校正版（edited.jsonl）"):
            edited_path = os.path.join(
                tempfile.gettempdir(),
                f"{lesson_id}_edited.jsonl"
            )
            _save_df_to_jsonl(edited, edited_path)
            st.session_state["edited_jsonl_path"] = edited_path
            st.success(f"已儲存：{edited_path}")

    with col_b:
        if st.button("↩️ 復原為 ASR 原稿"):
            st.session_state.pop("edited_jsonl_path", None)
            st.experimental_rerun()

    with col_c:
        if "edited_jsonl_path" in st.session_state:
            st.info("目前將使用：校正版（edited.jsonl）")
        else:
            st.info("目前將使用：ASR 原稿")
else:
    st.info("請先完成轉寫（上一步）。")

# ================== 3.6) AI 校潤逐字稿 ==================
st.markdown("### 3.6) （可選）AI 校潤逐字稿")
glossary = st.text_area(
    "專有名詞詞彙表（可選，用逗號分隔，如：卷積, 池化, 批次正規化, CIFAR-10）",
    value=""
)

def ai_polish_texts(rows, model_name: str):
    from openai import OpenAI
    client = OpenAI()
    gloss = [w.strip() for w in glossary.split(",") if w.strip()]
    sys_prompt = (
        "你是逐字稿校對助理，請修正中文與中英夾雜的逐字稿："
        "1) 加入適當標點與分句；2) 修正明顯錯字；3) 保留口語但避免贅詞；"
        "4) 若出現下列專有名詞請一致化拼寫：" + ("、".join(gloss) if gloss else "（無）") +
        "。只輸出修正後文字，不要解釋。"
    )
    out = []
    for r in rows:
        user_content = r["text"]
        resp = client.responses.create(
            model=model_name,
            input=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.2
        )
        out.append(resp.output_text.strip())
    return out

if "jsonl_path" in st.session_state:
    df_current = st.session_state.get("editor_df", _load_jsonl_to_df(st.session_state["jsonl_path"]))
    can_ai = provider == "openai" and bool(os.environ.get("OPENAI_API_KEY", ""))
    btn_label = "✨ AI 校潤目前表格中的 text 欄位"
    if st.button(btn_label, disabled=not can_ai):
        try:
            with st.spinner("AI 校潤中…"):
                model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
                polished = ai_polish_texts(df_current.to_dict("records"), model_name)
                df_current["text"] = polished
                st.session_state["editor_df"] = df_current
                st.success("AI 校潤完成（已更新表格），請再點『儲存為校正版』。")
        except Exception as e:
            st.error(f"AI 校潤失敗：{e}")
    if not can_ai:
        st.caption("（使用 OpenAI provider 且金鑰有效時才能啟用 AI 校潤）")

# ================== 預覽 & 下載 ==================
st.subheader("4) 預覽與下載")
if "summary_md" in st.session_state:
    st.markdown(st.session_state["summary_md"])
    st.download_button(
        "下載 summary.md",
        data=st.session_state["summary_md"].encode("utf-8"),
        file_name=f"{lesson_id}_summary.md",
        mime="text/markdown"
    )
elif "jsonl_path" in st.session_state:
    st.info("已完成轉寫，請按『產生摘要（Markdown）』。")
else:
    st.info("上傳音檔並完成轉寫後，這裡會出現摘要預覽與下載。")

st.divider()
st.caption("⚠️ 法遵提醒：錄音前務必取得授課者同意；輸出檔僅供個人複習，不公開散布。")
