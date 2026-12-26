"""Global configuration, model registries, and reference texts."""

import os
from pathlib import Path
from typing import Any
import torch

try:
    from dotenv import load_dotenv
    # Load .env if present
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

from src.compat import preload_liblzma

# Ensure liblzma is loaded before any subsequent kenlm import
preload_liblzma()

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
N_SAMPLES = 480000  # 30s @ 16kHz
CHUNK_DURATION_MIN = 5

# --- Model Registries ---
ZH_ASR_MODEL = os.getenv("ZH_ASR_MODEL", "phate334/Breeze-ASR-25-int8-CT2")
FAST_LID_MODEL = os.getenv("FAST_LID_MODEL", "Systran/faster-whisper-base")
ZH_ANCHOR_MODEL = os.getenv("ZH_ANCHOR_MODEL", "phate334/Breeze-ASR-25-int8-CT2")
ZH_ALIGN_MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn"
MLX_MODELS_DIR = ROOT_DIR / "mlx_models"
BO_WHISPER_MODEL = os.getenv("BO_WHISPER_MODEL", "GarchenArchive/whisper-large-v3-turbo-tibetan-buddhist")
BO_MPS_WHISPER_MODEL = BO_WHISPER_MODEL  # Backward-compatible alias
BO_MLX_WHISPER_DIR = Path(
    os.getenv("BO_MLX_WHISPER_DIR", str(MLX_MODELS_DIR / BO_WHISPER_MODEL.replace("/", "_")))
)
BO_WHISPER_BACKEND = os.getenv("BO_WHISPER_BACKEND", "auto").strip().lower()  # 'auto', 'mlx', or 'mps'
BO_MAX_NEW_TOKENS = int(os.getenv("BO_MAX_NEW_TOKENS", "442"))
# Tibetan uses ~45 UTF-8 byte tokens/sec and Whisper stops at 448; keep slices <= 9.5s (8.5s + 1.0s tail)
BO_SLICE_TARGET_SEC = float(os.getenv("BO_SLICE_TARGET_SEC", "7.5"))
BO_SLICE_MIN_SEC = float(os.getenv("BO_SLICE_MIN_SEC", "4.8"))
BO_SLICE_MAX_SEC = float(os.getenv("BO_SLICE_MAX_SEC", "8.5"))
BO_SLICE_TAIL_MERGE_SEC = float(os.getenv("BO_SLICE_TAIL_MERGE_SEC", "1.0"))
BO_ALIGN_MODEL = "openpecha/op-wav2vec2-ft-v17"
BO_KENLM_BIN_PATH = CACHE_DIR / "bokenlm_dharma_syl_3gram.bin"
BO_KENLM_FALLBACK_BIN_PATH = CACHE_DIR / "bokenlm_syl_v04_3gram.bin"
BO_KENLM_ARPA_PATH = CACHE_DIR / "bokenlm_syl_v04_3gram.arpa"

# --- Device Detection ---
def get_default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_default_compute_type(device: str) -> str:
    if device == "cuda":
        return "float16"
    return "float32"


# --- Lamrim Chenmo Reference Presets ---
LAMRIM_PRESETS: dict[str, str] = {
    "1": """
本堂課進度：《菩提道次第廣論》卷一・第 1 頁（皈敬頌、造者殊勝、法殊勝、講聞軌理）
- 皈敬頌（མཆོད་བརྗོད）：南無姑如曼殊廓喀耶（ན་མོ་གུ་རུ་མཉྫུ་གྷོ་ཥཱ་ཡ། 頂禮上師妙吉祥音）
- 俱胝圓滿妙善所生身，成滿無邊眾生希願語，如實觀見無餘所知意，怙主無上釋迦尊前禮。
- 佛陀（སངས་རྒྱས）、薄伽梵（བཅོམ་ལྡན་འདས）、釋迦牟尼佛（ཤཱཀྱ་ཐུབ་པ）
- 文殊師利菩薩（འཇམ་དཔལ་དབྱངས）、慈氏彌勒菩薩（བྱམས་པ་མགོན་པོ）
- 龍樹菩薩（ཀླུ་སྒྲུབ）、聖勇/無著菩薩（ཐོགས་མེད）、月稱菩薩（ཟླ་བ་གྲགས་པ）、世親菩薩（དབྱིག་གཉེན）
- 阿底峽尊者（ཇོ་བོ་རྗེ་དཔལ་ལྡན་ཨ་ཏི་ཤ / མར་མེ་མཛད་དཔལ་ཡེ་ཤེས）、宗喀巴大師（རྗེ་ཙོང་ཁ་པ）
- 造者殊勝（མཛད་པ་པོ་ཆེ་བའི་ཡོན་ཏན）、法殊勝（ཆོས་ཀྱི་ཆེ་བའི་ཡོན་ཏན）、如何講聞相應正法（ཆོས་ཇི་ལྟར་ཉན་བཤད་བྱ་བའི་ཚུལ）
""".strip(),
    "15": """
本堂課進度：《菩提道次第廣論》道前基礎・如何說聞二種殊勝相應正法（約第 15~16 頁：聽聞軌理、講說軌理）
- 科判：如何說聞二種殊勝相應正法（ཆོས་ཇི་ལྟར་ཉན་བཤད་བྱ་བའི་ཚུལ）、聽聞軌理（ཉན་པའི་ཚུལ）、講說軌理（བཤད་པའི་ཚུལ）、於完結時共作軌理（མཇུག་ཏུ་ཐུན་མོང་དུ་བྱ་བའི་ཚུལ）
- 思惟聞法所有勝利（ཐོས་པའི་ཕན་ཡོན）：
  - 《聽聞集》（ཐོས་པའི་ཚོམས）：由聞知諸法，由聞遮諸惡，由聞斷無義，由聞得涅槃（ཐོས་པས་ཆོས་རྣམས་ཤེས་པར་འགྱུར། ཐོས་པས་སྡིག་པ་ལྡོག་པར་བྱེད། ཐོས་པས་དོན་མེད་སྤོང་བར་བྱེད། ཐོས་པས་མྱ་ངན་འདས་པ་འཐོབ།）。黑暗障室縱具眼莫見，生人具慧未聞不知善惡法；具眼得燈見諸色，聽聞能知善惡法。
  - 《本生論》（སྐྱེས་རབས）：聽聞隨轉修心要，少力即脫生死城。
  - 五想聽聞正法（引《菩薩地》）：珍寶想（དཀོན་པོ་རིན་པོ་ཆེའི་འདུ་ཤེས）、眼目想（མིག་གི་འདུ་ཤེས）、光明想（སྣང་བའི་འདུ་ཤེས）、大勝利想（ཕན་ཡོན་ཆེན་པོའི་འདུ་ཤེས）、無罪想（ཉེས་པ་མེད་པའི་འདུ་ཤེས）。
- 於法法師發起承事（ཆོས་དང་ཆོས་སྨྲ་བ་ལ་རིམ་གྲོ་བསྐྱེད་པ）：引《地藏經》起如佛想，離高舉、離輕蔑雜染、不作意五處所；引《本生論》處極低劣座，如病聽醫言。
- 正聞軌理（正聽軌理）：
  - 斷器三過（སྣོད་ཀྱི་སྐྱོན་གསུམ）：若器倒覆（ཁ་སྦུབ་པ，若不屬耳）、縱向上然不淨潔（དྲི་མ་ཅན，若有邪執）、雖淨潔若底穿漏（ཞབས་རྡོལ་བ，不持文義忘念失壞）。
  - 依六種想（依六想）：病者想（ནད་པའི་འདུ་ཤེས）、醫者想（སྨན་པའི་འདུ་ཤེས）、藥物想（སྨན་གྱི་འདུ་ཤེས）、療病想/起殷重修想（ནད་འཚོ་བའི་འདུ་ཤེས）、善士想/如來想（དེ་བཞིན་གཤེགས་པ་ལ་སྐྱེས་བུ་དམ་པའི་འདུ་ཤེས）、法久住想（ཆོས་ཀྱི་ཚུལ་ལ་ཡུན་རིང་དུ་གནས་པའི་འདུ་ཤེས）。
""".strip(),
    "73": """
《菩提道次第廣論》道前基礎～共下士道（約第 72~76 頁：於暇滿依如何取心要之理、次第引導）
- 科判：依已如何修心之理（ཐོག་མར་བསྟེན་ནས་བློ་ཇི་ལྟར་སྦྱང་བ）、於暇滿依如何取心要之理（དལ་བའི་རྟེན་ལ་སྙིང་པོ་ལེན་པའི་ཚུལ）、勸取暇滿大義（དལ་བའི་རྟེན་ལ་སྙིང་པོ་བླང་བའི་ཆེད་དུ་བསྐུལ་བ）、第二正明取心要之理分三（གཉིས་པ་སྙིང་པོ་ལེན་ཚུལ་དངོས་ལ་གསུམ）
- 三士道次科判：於共下士道次修心（སྐྱེས་བུ་ཆུང་ངུ་དང་ཐུན་མོང་བའི་ལམ་གྱི་རིམ་པ）、共中士（འབྲིང་དང་ཐུན་མོང་བའི་ལམ་）、上士（སྐྱེས་བུ་ཆེན་པོའི་ལམ་）；修下士意樂（ཆུང་ངུའི་བསམ་པ་སྦྱང་བ）、彼生起之量（དེ་སྐྱེས་པའི་ཚད）、除遣此中邪執（དེ་ལ་ལོག་རྟོག་སེལ་བ）
- 聖天菩薩《四百論》（ཨཱརྱ་དེ་བའི་བཞི་བརྒྱ་པ）：བསོད་ནམས་མིན་པ་དང་པོར་བཟློག །བར་དུ་བདག་ནི་བཟློག་པ་དང་། །ཐ་མར་ལྟ་ཞིག་ཀུན་བཟློག་ནས། །དེ་ལྟར་ཤེས་དེ་མཁས་པ་ཡིན། །（先遮止非福，中應遣除我，後遮一切見，若知此為智）
- 密咒與共道基礎：諸極利根中最利根者（དབང་པོ་ཆེས་ཤིན་ཏུ་རྣོ་བ）、比佛還稀有的金剛乘，是二種悉地之寶藏的甚深義（སངས་རྒྱས་ལས་ཀྱང་དཀོན་པའི་རྡོ་རྗེ་ཐེག་པ། དངོས་གྲུབ་གཉིས་ཀྱི་གཏེར་གྱུར་ཟབ་མོའི་དོན།）
- 暇滿與名相：八暇十滿（དལ་བརྒྱད་འབྱོར་བཅུ）、十八暇滿（དལ་འབྱོར་བཅོ་བརྒྱད）、增上生（མངོན་པར་མཐོ་བ）、決定勝（ངེས་ལེགས）
""".strip(),
    "77": """
《菩提道次第廣論》共下士道・正修念死無常前（約第 77~78 頁：念死四科判、常人怖畏死法）
- 念死四科判：未修念死過患（མ་བསྒོམས་པའི་ཉེས་དམིགས）、修習勝利（བསྒོམས་པའི་ཕན་ཡོན）、當發何等念死之心（འཆི་བ་དྲན་པའི་བློ་གང་ཞིག་བསྐྱེད་པ）、正修念死之理（ཇི་ལྟར་བསྒོམ་པའི་ཚུལ）
- 常人怖畏死法 vs 修行人之念死心：怕與配偶、親友、財富分離而產生的苦受，只會令貪著更增長（ཆགས་པ་འཕེལ་）；當思惟自己具備思惟暇滿、後世、解脫與一切智之能力卻不去運用、白白死去之惋惜恐懼，方是《道次第》所說念死之心。
- 善惡二趣對照：能言善解的人類（སྨྲ་ཤེས་དོན་གོ་བའི་འགྲོ་བ་མི）與愚癡被驅使之畜生（གླེན་ཞིང་གཏི་མུག་པའི་དུད་འགྲོ）。
""".strip(),
    "79": """
本堂課進度：《菩提道次第廣論》共下士道・思惟死無常・思惟決定死（第 79~80 頁）
- 思惟壽命無增每日減少，中間生存之際全無不減壽量之時。
- 悉被老病使者所牽，唯為死故導令前行（ན་བ་དང་རྒ་བའི་ཕོ་ཉས་ཁྲིད་ནས། འཆི་བའི་ཆེད་དུ་འགྲོ་བ་ཁོ་ནར་ཟད་པ）。
- 譬如從諸高峰墮時，未至地前空墜之際，不應歡樂（དཔེར་ན་བྲག་མཐོན་པོའི་རྩེ་མོ་ནས་ལྷུང་བ་ས་ལ་མ་ལྷུང་བའི་བར་སྣང་ལ་འགྲོ་བའི་སྐབས་དེ་ལ་དགའ་བ་མི་རིགས་པ་བཞིན）。
- འཆི་བདག་ (死主閻羅)、འཆི་བ་མི་རྟག་པ་ (死無常)、ཚེ་ལ་ངེས་པ་མེད་པ་ (壽無定準)、བག་མེད་ (放逸)
""".strip(),
    "80": """
本堂課進度：《菩提道次第廣論》共下士道・思惟死無常・思惟決定死（第 80 頁）
- 思惟壽命無增每日減少，中間生存之際全無不減壽量之時。
- 首從入胎，即無剎那而能安住，唯是趣向他世而行，故於中間生存之際，悉被老病使者所牽，唯為死故導令前行（ན་བ་དང་རྒ་བའི་ཕོ་ཉས་ཁྲིད་ནས། འཆི་བའི་ཆེད་དུ་འགྲོ་བ་ཁོ་ནར་ཟད་པ）。
- 故不應計於存活際，不趣後世安住歡喜，譬如從諸高峰墮時，未至地前空墜之際，不應歡樂（དཔེར་ན་བྲག་མཐོན་པོའི་རྩེ་མོ་ནས་ལྷུང་བ་ས་ལ་མ་ལྷུང་བའི་བར་སྣང་ལ་འགྲོ་བའི་སྐབས་དེ་ལ་དགའ་བ་མི་རིགས་པ་བཞིན）。
- 《四百頌釋》（བཞི་བརྒྱ་པའི་འགྲེལ་པ）引經：人中勇識如初夜，安住世間胎胞中，彼從此後日日中，全無暫息趣死前。
- 《破四倒論》（ཕྱིན་ཅི་ལོག་བཞི་བཟློག་པའི་བསྟན་བཅོས）：如從險峰墮地壞，豈於此空受安樂？從生為死常奔馳，有情於中豈得樂？
- 《本生論》（སྐྱེས་རབས）：現有老病死作害，大勢怨敵無能遮，定赴他世苦惱處，誰有心知思愛此？（སེམས་དང་ལྡན་པའི་སྐྱེ་བོ་ཤེས་ལྡན་ཅིག་ཡིན་ན...）
- འཆི་བདག་ (死主閻羅)、འཆི་བ་མི་རྟག་པ་ (死無常)、ཚེ་ལ་ངེས་པ་མེད་པ་ (壽無定準)、བག་མེད་ (放逸)、སྙིང་རྗེ་ (悲憫)
""".strip(),
    "81": """
本堂課進度：《菩提道次第廣論》共下士道・思惟死無常・思惟決定死（第 81 頁）
- 《本生論》（སྐྱེས་རབས）：現有老病死作害，大勢怨敵無能遮，定赴他世苦惱處，誰有心知思愛此？
- 智者辨別慧：若知如是無悲愍，未來定死，智者誰復放逸？
- འཆི་བདག་ (死主閻羅)、འཆི་བ་མི་རྟག་པ་ (死無常)、སྐྱེས་རབས (本生論)、བག་མེད་ (放逸)
""".strip(),
}


def _collect_nearby_lamrim_presets(page_num: int, lookback: int = 8) -> str | None:
    """Collects matching page preset plus nearby preceding presets (review context)."""
    numeric_pages = sorted(int(k) for k in LAMRIM_PRESETS if k.isdigit())
    matched = [p for p in numeric_pages if (page_num - lookback) <= p <= page_num]
    if not matched:
        return None
    sections = [LAMRIM_PRESETS[str(p)] for p in matched]
    return "\n\n".join(sections)


def resolve_lamrim_reference(ref_arg: str | None, audio_path: str | Path | None = None) -> str:
    """Resolves reference text from a page/range, audio filename, file path, or custom string.

    Combines curated bilingual presets with Local Scripture RAG (24-Juan CBETA Lamrim B0067
    full text across pages 1..560 and structured《修心日光》bilingual sections).
    """
    from src.scripture_rag import (
        infer_reference_from_audio_path,
        retrieve_lamrim_page_window,
        retrieve_lojong_sunlight_reference,
    )

    if not ref_arg or str(ref_arg).strip().lower() == "auto":
        if audio_path is not None:
            inferred = infer_reference_from_audio_path(audio_path)
            if inferred:
                if "《修心日光》" in inferred:
                    return inferred
                ref_arg = inferred
        if not ref_arg or str(ref_arg).strip().lower() == "auto":
            ref_arg = "1"

    raw = str(ref_arg).strip()
    cleaned = raw.lower().lstrip("p").lstrip("0") or "0"

    if "-" in cleaned and len(raw) <= 16:
        parts = [p.strip().lstrip("p").lstrip("0") or "0" for p in cleaned.split("-", 1)]
        if all(p.isdigit() for p in parts):
            lo, hi = int(parts[0]), int(parts[1])
            if lo > hi:
                lo, hi = hi, lo
            blocks: list[str] = []
            numeric_pages = sorted(int(k) for k in LAMRIM_PRESETS if k.isdigit())
            matched = [p for p in numeric_pages if lo <= p <= hi]
            if matched:
                blocks.append("\n\n".join(LAMRIM_PRESETS[str(p)] for p in matched))
            rag_win = retrieve_lamrim_page_window(lo, hi)
            if rag_win:
                blocks.append(rag_win)
            if blocks:
                return "\n\n".join(blocks)

    if cleaned.isdigit():
        pg = int(cleaned)
        blocks = []
        combined = _collect_nearby_lamrim_presets(pg, lookback=8)
        if combined:
            blocks.append(combined)
        if 1 <= pg <= 560:
            rag_win = retrieve_lamrim_page_window(pg, pg)
            if rag_win:
                blocks.append(rag_win)
        if blocks:
            return "\n\n".join(blocks)

    if cleaned in LAMRIM_PRESETS:
        return LAMRIM_PRESETS[cleaned]
    if raw in LAMRIM_PRESETS:
        return LAMRIM_PRESETS[raw]
    try:
        p = Path(ref_arg)
        if p.exists() and p.is_file():
            return p.read_text(encoding="utf-8").strip()
    except OSError:
        # Long raw text strings are not valid file names; treat as raw reference text
        pass

    if "修心日光" in raw and len(raw) < 700:
        import re as _re

        m_pg = _re.search(r"(?:第\s*|p[-_\s]*)0*(\d+)", raw, flags=_re.IGNORECASE)
        pg_hint = int(m_pg.group(1)) if m_pg else None
        lojong_supp = retrieve_lojong_sunlight_reference(page_hint=pg_hint)
        return f"{raw}\n\n{lojong_supp}".strip()

    return raw


# --- Vertex AI / Gemini Configuration ---
def get_vertex_config() -> dict[str, Any]:
    project = os.getenv("VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT", "gen-lang-client-0883795355")
    location = os.getenv("VERTEX_LOCATION", "global")
    api_key = os.getenv("GOOGLE_CLOUD_API_KEY", "")
    model_name = os.getenv("VERTEX_MODEL_NAME", "gemini-3.1-pro-preview")
    staging_gcs = os.getenv("VERTEX_STAGING_GCS_PREFIX", "gs://webuddhist/vertex-staging")
    thinking_level = os.getenv("VERTEX_THINKING_LEVEL", "LOW")
    audio_grounding = os.getenv("VERTEX_AUDIO_GROUNDING", "turn").strip().lower()
    if audio_grounding not in {"turn", "targeted", "none"}:
        audio_grounding = "turn"

    return {
        "enabled": True,
        "mode": "hybrid_openpecha_vertex",
        "two_pass": True,
        "project": project,
        "location": location,
        "api_key": api_key,
        "model_name": model_name,
        "staging_gcs_prefix": staging_gcs,
        "thinking_level": thinking_level,
        "audio_grounding": audio_grounding,
        "use_zh_anchor": os.getenv("USE_ZH_ANCHOR", "1").strip().lower() not in {"0", "false", "no"},
        "enable_pass3_audit": os.getenv("ENABLE_PASS3_AUDIT", "1").strip().lower() not in {"0", "false", "no"},
        "turn_chunking": os.getenv("TURN_CHUNKING", "1").strip().lower() not in {"0", "false", "no"},
        "max_output_tokens": int(os.getenv("VERTEX_MAX_OUTPUT_TOKENS", "65535")),
        "pass3_audit_thinking_level": os.getenv("VERTEX_PASS3_AUDIT_THINKING_LEVEL", "HIGH").strip().upper(),
        "pass3_audit_thinking_budget": int(os.getenv("VERTEX_PASS3_AUDIT_THINKING_BUDGET", "0")),
        "pass3_fix_thinking_budget": int(os.getenv("VERTEX_PASS3_FIX_THINKING_BUDGET", "8192")),
        "pass3_audit_max_output_tokens": int(os.getenv("VERTEX_PASS3_AUDIT_MAX_OUTPUT_TOKENS", "32768")),
        "pass3_fix_max_output_tokens": int(os.getenv("VERTEX_PASS3_FIX_MAX_OUTPUT_TOKENS", "16384")),
        "pass3_max_flagged": int(os.getenv("VERTEX_PASS3_MAX_FLAGGED", "12")),
        "pass3_max_groups": int(os.getenv("VERTEX_PASS3_MAX_GROUPS", "12")),
        "retry_attempts": int(os.getenv("VERTEX_RETRY_ATTEMPTS", "5")),
        "retry_initial_delay_sec": float(os.getenv("VERTEX_RETRY_INITIAL_DELAY_SEC", "5")),
        "retry_backoff_multiplier": float(os.getenv("VERTEX_RETRY_BACKOFF_MULTIPLIER", "2")),
        "retry_max_delay_sec": float(os.getenv("VERTEX_RETRY_MAX_DELAY_SEC", "60")),
        "min_request_interval_sec": float(os.getenv("VERTEX_REQUEST_PAUSE_SEC", "2")),
    }
