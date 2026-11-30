"""ASR and Alignment Model loaders (Whisper, Wav2Vec2 CTC, BoKenlm)."""

import os
from pathlib import Path
from typing import Any
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.generation import GenerationMixin
import whisperx

from src.compat import preload_liblzma
from src.config import (
    BO_ALIGN_MODEL,
    BO_KENLM_ARPA_PATH,
    BO_KENLM_BIN_PATH,
    BO_KENLM_FALLBACK_BIN_PATH,
    BO_MPS_WHISPER_MODEL,
    FAST_LID_MODEL,
    SAMPLE_RATE,
    ZH_ALIGN_MODEL,
    ZH_ANCHOR_MODEL,
    ZH_ASR_MODEL,
)

preload_liblzma()

_BO_CTC_BEAM_DECODER_CACHE: dict[str, Any] = {}


class MPSWhisperPipeline:
    """Runs batch inference for Tibetan Whisper on Apple Silicon MPS (or CUDA/CPU).

    Uses float32 on MPS to avoid SDPA cross-attention overflow and custom prompt IDs.
    """

    def __init__(self, model_id: str = BO_MPS_WHISPER_MODEL, device: str = "mps", batch_size: int = 6):
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self._gen_fn = GenerationMixin.generate
        try:
            self.processor = WhisperProcessor.from_pretrained(model_id)
        except TypeError:
            from transformers import WhisperFeatureExtractor, WhisperTokenizer

            self.processor = WhisperProcessor(
                WhisperFeatureExtractor.from_pretrained(model_id),
                WhisperTokenizer.from_pretrained(model_id),
            )
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()
        self.model.generation_config.forced_decoder_ids = None
        self.model.config.forced_decoder_ids = None

        tokenizer = self.processor.tokenizer
        sot_seq = tokenizer.prefix_tokens
        bo_token_id = tokenizer.convert_tokens_to_ids("<|bo|>")
        transcribe_id = tokenizer.convert_tokens_to_ids("<|transcribe|>")
        notimestamps_id = tokenizer.convert_tokens_to_ids("<|notimestamps|>")

        if bo_token_id is not None and transcribe_id is not None and notimestamps_id is not None:
            self.prompt_ids = [tokenizer.convert_tokens_to_ids("<|startoftranscript|>"), bo_token_id, transcribe_id, notimestamps_id]
        else:
            self.prompt_ids = sot_seq

    def transcribe_batch(self, audio_chunks: list[np.ndarray]) -> list[str]:
        if not audio_chunks:
            return []
        results = []
        for i in range(0, len(audio_chunks), self.batch_size):
            batch = audio_chunks[i : i + self.batch_size]
            inputs = self.processor(batch, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            feats = inputs.input_features.to(self.device, dtype=torch.float32)
            dec_ids = torch.tensor([self.prompt_ids] * len(batch), dtype=torch.long, device=self.device)

            with torch.no_grad():
                gen_ids = self._gen_fn(
                    self.model,
                    inputs=feats,
                    decoder_input_ids=dec_ids,
                    max_new_tokens=96,
                    do_sample=False,
                    num_beams=1,
                    repetition_penalty=1.35,
                    no_repeat_ngram_size=3,
                    length_penalty=1.0,
                )
            if self.device == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
            decoded = self.processor.batch_decode(gen_ids, skip_special_tokens=True)
            for txt in decoded:
                t = (txt or "").strip()
                if t and t.isascii():
                    t = clean_wylie_repetitions(t)
                results.append(t)
        return results


def load_unigram_set_from_arpa(arpa_path: str | Path) -> set[str]:
    """Reads 1-grams from an ARPA file."""
    unigrams = set()
    in_1grams = False
    with open(arpa_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if stripped == "\\1-grams:":
                in_1grams = True
                continue
            if stripped.startswith("\\") and stripped.endswith(":") and in_1grams:
                break
            if in_1grams and stripped:
                parts = stripped.split("\t")
                if len(parts) >= 2 and parts[1].strip():
                    word = parts[1].strip()
                    if not word.startswith("<") and not word.endswith(">"):
                        unigrams.add(word)
    return unigrams


def _resolve_default_kenlm_path() -> Path:
    for candidate in (BO_KENLM_BIN_PATH, BO_KENLM_FALLBACK_BIN_PATH, BO_KENLM_ARPA_PATH):
        if Path(candidate).exists():
            return Path(candidate)
    return Path(BO_KENLM_ARPA_PATH)


def _load_unigrams_for_lm(lm_path: Path) -> set[str]:
    companion = lm_path.with_suffix(".unigrams.txt")
    if companion.exists():
        return {line.strip() for line in companion.read_text(encoding="utf-8").splitlines() if line.strip()}
    if lm_path.suffix == ".arpa" and lm_path.exists():
        return load_unigram_set_from_arpa(lm_path)
    arpa_fallback = Path(BO_KENLM_ARPA_PATH)
    if arpa_fallback.with_suffix(".unigrams.txt").exists():
        return {
            line.strip()
            for line in arpa_fallback.with_suffix(".unigrams.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    if arpa_fallback.exists():
        return load_unigram_set_from_arpa(arpa_fallback)
    return set()


def get_or_build_bo_ctc_decoder(bo_align_tuple: Any, arpa_path: str | Path | None = None) -> Any:
    """Builds and caches pyctcdecode + binary Dharma BoKenlm beam search decoder."""
    if not bo_align_tuple:
        return None
    lm_path = Path(arpa_path) if arpa_path is not None else _resolve_default_kenlm_path()

    lm_str = str(lm_path.resolve())
    if not os.path.exists(lm_str):
        return None
    if lm_str in _BO_CTC_BEAM_DECODER_CACHE:
        return _BO_CTC_BEAM_DECODER_CACHE[lm_str]

    from pyctcdecode import build_ctcdecoder

    _, align_meta = bo_align_tuple
    dictionary = align_meta["dictionary"]
    labels = [None] * len(dictionary)
    for ch, idx in dictionary.items():
        try:
            labels[int(idx)] = str(ch)
        except (ValueError, TypeError):
            labels[int(ch)] = str(idx)

    valid_chars = {c for c in labels if len(c) == 1 and c != " "}
    raw_unigrams = _load_unigrams_for_lm(lm_path)
    clean_unigrams = [u for u in raw_unigrams if u and all(c in valid_chars for c in u)]

    decoder = build_ctcdecoder(
        labels=labels,
        kenlm_model_path=lm_str,
        unigrams=clean_unigrams or None,
        alpha=0.5,
        beta=1.0,
    )
    _BO_CTC_BEAM_DECODER_CACHE[lm_str] = decoder
    return decoder


def clean_wylie_repetitions(text: str) -> str:
    """Removes accidental tail repetition loops produced by Wylie acoustic models."""
    text = (text or "").strip()
    if not text:
        return ""
    words = text.split()
    if len(words) <= 2:
        return text
    changed = True
    while changed:
        changed = False
        for n in range(min(8, len(words) // 2), 0, -1):
            i = 0
            out = []
            while i < len(words):
                gram = words[i : i + n]
                if i + 2 * n <= len(words) and words[i + n : i + 2 * n] == gram:
                    out.extend(gram)
                    i += n
                    while i + n <= len(words) and words[i : i + n] == gram:
                        i += n
                    changed = True
                else:
                    out.append(words[i])
                    i += 1
            words = out
    return " ".join(words)


def truncate_by_ctc_syllables(whisper_uni: str, ctc_uni: str, ratio: float = 1.18, extra_syl: int = 2) -> str:
    """Uses frame-synchronous CTC syllable count to truncate Whisper tail hallucinations."""
    if not whisper_uni or not ctc_uni:
        return whisper_uni
    ctc_syls = [s for s in ctc_uni.replace("།", "་").split("་") if s.strip()]
    w_syls = [s for s in whisper_uni.replace("།", "་").split("་") if s.strip()]
    max_syls = max(1, int(len(ctc_syls) * ratio) + extra_syl)
    if len(w_syls) > max_syls:
        return "་".join(w_syls[:max_syls]) + "་"
    return whisper_uni


def decode_wav2vec2_ctc_beam(
    audio_segment: np.ndarray,
    bo_align_tuple: Any,
    ctc_decoder: Any = None,
    beam_width: int = 32,
    device: str = "cpu",
    return_tuple: bool = False,
) -> str | tuple[str, str]:
    """Wav2Vec2 CTC Forward + Beam Search with BoKenlm Language Model."""
    if not bo_align_tuple or len(audio_segment) < 400:
        return ("", "") if return_tuple else ""

    if ctc_decoder is None:
        ctc_decoder = get_or_build_bo_ctc_decoder(bo_align_tuple)

    align_model, align_meta = bo_align_tuple
    dictionary = align_meta.get("dictionary", {})
    id_to_char = {v: k for k, v in dictionary.items()}

    wf = torch.from_numpy(audio_segment).float().unsqueeze(0)
    wf = (wf - wf.mean()) / torch.sqrt(wf.var() + 1e-7)
    dev = "mps" if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
    wf = wf.to(dev)

    with torch.no_grad():
        logits_tensor = align_model(wf).logits[0]
        logits = logits_tensor.cpu().numpy()

    # Greedy decode
    pred_ids = np.argmax(logits, axis=-1).tolist()
    collapsed = []
    prev = None
    for pid in pred_ids:
        if pid != prev:
            ch = id_to_char.get(pid, "")
            if ch and ch.lower() not in {"[pad]", "<pad>", "<s>", "</s>", "[unk]", "<unk>", "|"}:
                collapsed.append("་" if ch == " " else ch)
        prev = pid
    greedy_txt = "".join(collapsed).replace("་་", "་").strip("་ ")

    # KenLM Beam Search decode
    if ctc_decoder is not None:
        try:
            beam_raw = ctc_decoder.decode(logits, beam_width=beam_width)
            beam_txt = "་".join(w for w in beam_raw.split(" ") if w.strip())
            if beam_txt and not beam_txt.endswith(("་", "།")):
                beam_txt += "་"
        except Exception:
            beam_txt = greedy_txt
    else:
        beam_txt = greedy_txt

    if return_tuple:
        return beam_txt, greedy_txt
    return beam_txt or greedy_txt


_S2T_CONVERTER: Any = None


def _to_traditional_zh(text: str) -> str:
    global _S2T_CONVERTER
    if not text:
        return ""
    try:
        if _S2T_CONVERTER is None:
            import opencc

            _S2T_CONVERTER = opencc.OpenCC("s2tw")
        return _S2T_CONVERTER.convert(text)
    except Exception:
        return text


def transcribe_zh_anchor_text(
    zh_anchor_model: Any,
    audio_chunk: np.ndarray,
    initial_prompt: str | None = None,
) -> str:
    """Mandarin transcription for interpreter disambiguation anchor with Dharma prompt & Traditional output."""
    if zh_anchor_model is None or len(audio_chunk) < int(0.4 * SAMPLE_RATE):
        return ""
    try:
        from faster_whisper import WhisperModel

        fw_model = (
            zh_anchor_model
            if isinstance(zh_anchor_model, WhisperModel)
            else getattr(zh_anchor_model, "model", zh_anchor_model)
        )
        kwargs: dict[str, Any] = {
            "language": "zh",
            "beam_size": 1,
            "condition_on_previous_text": False,
            "vad_filter": True,
        }
        if initial_prompt and initial_prompt.strip():
            kwargs["initial_prompt"] = initial_prompt.strip()
        segs, _ = fw_model.transcribe(audio_chunk, **kwargs)
        raw = " ".join((s.text or "").strip() for s in segs).strip()
        return _to_traditional_zh(raw)
    except Exception as e:
        print(f"[WARN] zh_anchor transcription failed: {e}")
        return ""


def load_vad_and_lid_models(device: str) -> dict[str, Any]:
    """Loads MPS-accelerated Pyannote VAD + fast two-tier int8 LID models (~4x less RAM, ~20x faster)."""
    from faster_whisper import WhisperModel
    from whisperx.vads import Pyannote

    vad_dev = (
        torch.device("mps")
        if (device == "mps" and torch.backends.mps.is_available())
        else (torch.device("cuda") if (device == "cuda" and torch.cuda.is_available()) else torch.device("cpu"))
    )
    vad_model = Pyannote(vad_dev, use_auth_token=None, model_fp=None, vad_onset=0.45, vad_offset=0.30)

    ct_dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    ct_type = "float16" if ct_dev == "cuda" else "int8"
    cpu_threads = max(4, min(8, os.cpu_count() or 8))

    lid_fast = WhisperModel(FAST_LID_MODEL, device=ct_dev, compute_type=ct_type, cpu_threads=cpu_threads)
    lid_verifier = WhisperModel(ZH_ANCHOR_MODEL, device=ct_dev, compute_type=ct_type, cpu_threads=cpu_threads)
    return {
        "vad_model": vad_model,
        "lid_fast": lid_fast,
        "lid_verifier": lid_verifier,
    }


def load_all_models(
    device: str,
    compute_type: str,
    transcribe_zh: bool = False,
    use_mps_for_bo: bool = True,
    load_zh_anchor: bool = True,
    existing_vad_lid: dict[str, Any] | None = None,
    load_bo_models: bool = True,
) -> dict[str, Any]:
    """Loads and returns all requested ASR, Alignment, LID, and VAD models."""
    print(f"Loading models on device={device} (compute_type={compute_type})...")

    asr_models: dict[str, Any] = {}
    ct_dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    ct_type = "float16" if ct_dev == "cuda" else "int8"
    cpu_threads = max(4, min(8, os.cpu_count() or 8))

    # 1. Mandarin models: reuse already-loaded int8 CTranslate2 instance when possible
    zh_model = None
    if existing_vad_lid:
        asr_models["lid_fast"] = existing_vad_lid.get("lid_fast")
        asr_models["lid_verifier"] = existing_vad_lid.get("lid_verifier")
        vad_model = existing_vad_lid.get("vad_model")
    else:
        vad_model = None

    if transcribe_zh:
        if asr_models.get("lid_verifier") is not None and ZH_ASR_MODEL == ZH_ANCHOR_MODEL:
            zh_model = asr_models["lid_verifier"]
        else:
            from faster_whisper import WhisperModel

            zh_model = WhisperModel(ZH_ASR_MODEL, device=ct_dev, compute_type=ct_type, cpu_threads=cpu_threads)
        asr_models["zh"] = zh_model

    if load_zh_anchor and not transcribe_zh:
        if asr_models.get("lid_verifier") is not None:
            asr_models["zh_anchor"] = asr_models["lid_verifier"]
        else:
            try:
                from faster_whisper import WhisperModel

                asr_models["zh_anchor"] = WhisperModel(
                    ZH_ANCHOR_MODEL, device=ct_dev, compute_type=ct_type, cpu_threads=cpu_threads
                )
            except Exception as e:
                print(f"[WARN] Mandarin anchor model ({ZH_ANCHOR_MODEL}) unavailable ({e}).")

    if asr_models.get("zh") is None:
        # Provide fallback handle for legacy callers expecting asr_models["zh"]
        asr_models["zh"] = asr_models.get("zh_anchor") or asr_models.get("lid_fast")

    # 2. Tibetan ASR
    if load_bo_models:
        if use_mps_for_bo and device == "mps":
            bo_model = MPSWhisperPipeline(BO_MPS_WHISPER_MODEL, device="mps")
        else:
            bo_model = whisperx.load_model(
                BO_MPS_WHISPER_MODEL,
                device if device != "mps" else "cpu",
                compute_type=compute_type if device != "mps" else "float32",
                language="bo",
            )
        asr_models["bo"] = bo_model
    else:
        asr_models["bo"] = None

    # 3. Align models
    align_models = {"zh": None, "bo": None}
    if transcribe_zh:
        try:
            align_models["zh"] = whisperx.load_align_model("zh", ct_dev, model_name=ZH_ALIGN_MODEL)
        except Exception as e:
            print(f"[WARN] Chinese align model failed: {e}")

    if load_bo_models:
        try:
            align_dev = "mps" if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
            align_models["bo"] = whisperx.load_align_model("bo", align_dev, model_name=BO_ALIGN_MODEL)
        except Exception as e:
            print(f"[WARN] Tibetan align model failed: {e}")

    # 4. Ensure VAD model is available on MPS/CUDA/CPU
    if vad_model is None:
        from whisperx.vads import Pyannote

        vad_dev = (
            torch.device("mps")
            if (device == "mps" and torch.backends.mps.is_available())
            else (torch.device("cuda") if (device == "cuda" and torch.cuda.is_available()) else torch.device("cpu"))
        )
        vad_model = Pyannote(vad_dev, use_auth_token=None, model_fp=None, vad_onset=0.45, vad_offset=0.30)

    return {
        "asr_models": asr_models,
        "align_models": align_models,
        "vad_model": vad_model,
    }
