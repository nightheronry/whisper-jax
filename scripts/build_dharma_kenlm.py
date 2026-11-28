#!/usr/bin/env python3
"""Builds a Dharma-enriched Tibetan syllable 3-gram KenLM (.bin + .unigrams.txt).

Collects verified Tibetan utterances (`text_bo`) from local lecture transcripts plus
Tibetan glossary/scripture phrases, performs exact probability-preserving Jelinek-Mercer
interpolation with `bokenlm_syl_v04_3gram.arpa` (recomputing exact backoff weights so all
conditional distributions sum to 1.0), and compiles a compact binary trie via `build_binary`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import src.compat  # noqa: E402,F401

BASE_ARPA = ROOT_DIR / ".cache" / "bokenlm_syl_v04_3gram.arpa"
OUT_ARPA = ROOT_DIR / ".cache" / "bokenlm_dharma_syl_3gram.arpa"
OUT_BIN = ROOT_DIR / ".cache" / "bokenlm_dharma_syl_3gram.bin"
OUT_UNIGRAMS = ROOT_DIR / ".cache" / "bokenlm_dharma_syl_3gram.unigrams.txt"
BUILD_BINARY = ROOT_DIR / ".cache" / "bin" / "build_binary"

LOG10_FLOOR = -99.0


def extract_tibetan_syllable_sentences() -> list[list[str]]:
    sentences: list[list[str]] = []
    # 1. Verified lecture CSVs (excluding *_old_backup)
    for d in sorted(ROOT_DIR.iterdir()):
        if not d.is_dir() or d.name.endswith("_old_backup"):
            continue
        csv_path = d / "bilingual_transcript.csv"
        if not csv_path.exists():
            continue
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("lang") != "bo":
                    continue
                bo = (row.get("text_bo") or "").strip()
                if not bo:
                    continue
                # Split into clauses at shad `།` while keeping `།` token as in base ARPA
                clauses = re.split(r"(།+)", bo)
                cur: list[str] = []
                for part in clauses:
                    if not part.strip():
                        continue
                    if "།" in part:
                        if cur:
                            cur.append("།")
                            if len(cur) >= 2:
                                sentences.append(cur)
                            cur = []
                    else:
                        syls = [
                            s.strip()
                            for s in re.split(r"[་༔\s]+", part)
                            if s.strip() and re.search(r"[\u0f00-\u0fff]", s)
                        ]
                        cur.extend(syls)
                if len(cur) >= 2:
                    sentences.append(cur)

    # 2. Tibetan phrases from config & scripture_rag
    for src_file in [ROOT_DIR / "src" / "config.py", ROOT_DIR / "src" / "scripture_rag.py", ROOT_DIR / "src" / "vertex_service.py"]:
        if src_file.exists():
            txt = src_file.read_text(encoding="utf-8")
            for span in re.findall(r"[\u0f00-\u0fff][\u0f00-\u0fff\s]{2,}", txt):
                syls = [
                    s.strip()
                    for s in re.split(r"[་།༔\s]+", span)
                    if s.strip() and re.search(r"[\u0f00-\u0fff]", s)
                ]
                if len(syls) >= 2:
                    # Weight canonical Dharma terms/verses 3x
                    for _ in range(3):
                        sentences.append(syls)
    return sentences


def to_log10(p: float) -> float:
    if p <= 1e-30:
        return LOG10_FLOOR
    return math.log10(p)


def build_dharma_kenlm() -> None:
    if not BASE_ARPA.exists():
        raise FileNotFoundError(f"Base ARPA not found: {BASE_ARPA}")
    if not BUILD_BINARY.exists():
        raise FileNotFoundError(f"build_binary not found: {BUILD_BINARY}")

    sents = extract_tibetan_syllable_sentences()
    print(f"[1/4] Collected {len(sents):,} verified Tibetan clauses.")

    # Parse base ARPA 1-grams first to get base vocabulary & probabilities
    print("[2/4] Reading base 1-grams and counting Dharma N-grams...")
    base_uni_logp: dict[str, float] = {}
    base_uni_bo: dict[str, float] = {}
    section = 0
    with open(BASE_ARPA, encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line == "\\1-grams:":
                section = 1
                continue
            if line == "\\2-grams:":
                break
            if section == 1:
                parts = line.split("\t")
                if len(parts) >= 2:
                    lp = float(parts[0])
                    w = parts[1]
                    bo = float(parts[2]) if len(parts) >= 3 else 0.0
                    base_uni_logp[w] = lp
                    base_uni_bo[w] = bo

    # Count Dharma 1/2/3-grams restricted to valid Tibetan syllables (add novel clean Tibetan syllables if >=3 occurrences)
    raw_syl_counts: Counter[str] = Counter()
    for s in sents:
        for w in s:
            raw_syl_counts[w] += 1

    tib_re = re.compile(r"^[\u0f00-\u0fff]+$")
    novel_syls = {
        w for w, c in raw_syl_counts.items()
        if w not in base_uni_logp and c >= 3 and tib_re.match(w)
    }
    print(f"      Base vocab: {len(base_uni_logp):,} | Novel Dharma syllables (c>=3): {len(novel_syls):,}")

    vocab = set(base_uni_logp.keys()) | novel_syls
    dh_uni: Counter[str] = Counter()
    dh_bi: dict[str, Counter[str]] = defaultdict(Counter)
    dh_tri: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    for s in sents:
        seq = ["<s>"] + [w if w in vocab else "<unk>" for w in s] + ["</s>"]
        for w in seq[1:]:
            dh_uni[w] += 1
        for i in range(len(seq) - 1):
            dh_bi[seq[i]][seq[i + 1]] += 1
        for i in range(len(seq) - 2):
            # Only inject high-confidence Dharma trigrams (or keep all >=2 later)
            dh_tri[(seq[i], seq[i + 1])][seq[i + 2]] += 1

    # Filter Dharma bigrams/trigrams to c >= 2 so we only inject genuine attested sequences
    dh_bi = {w1: Counter({w2: c for w2, c in ctr.items() if c >= 2}) for w1, ctr in dh_bi.items()}
    dh_bi = {w1: ctr for w1, ctr in dh_bi.items() if sum(ctr.values()) >= 3}
    dh_tri = {h: Counter({w3: c for w3, c in ctr.items() if c >= 2}) for h, ctr in dh_tri.items()}
    dh_tri = {h: ctr for h, ctr in dh_tri.items() if sum(ctr.values()) >= 3}
    print(f"      Active Dharma bigram contexts: {len(dh_bi):,} | trigram contexts: {len(dh_tri):,}")

    # 1. Interpolate Unigram distribution (excluding <s> which has log10p=0 and mass=0 in generative event space)
    lam_uni = 0.08
    tot_dh_uni = sum(dh_uni.values())
    base_mass = sum(10.0 ** lp for w, lp in base_uni_logp.items() if w != "<s>" and lp > -90.0)
    new_uni_p: dict[str, float] = {}
    for w in vocab:
        if w == "<s>":
            continue
        p_b = (10.0 ** base_uni_logp[w]) / base_mass if (w in base_uni_logp and base_uni_logp[w] > -90.0) else 0.0
        p_d = dh_uni.get(w, 0) / tot_dh_uni if tot_dh_uni > 0 else 0.0
        new_uni_p[w] = max(1e-12, (1.0 - lam_uni) * p_b + lam_uni * p_d)
    norm_u = sum(new_uni_p.values())
    for w in new_uni_p:
        new_uni_p[w] /= norm_u
    new_uni_logp: dict[str, float] = {w: to_log10(p) for w, p in new_uni_p.items()}
    new_uni_logp["<s>"] = 0.0
    for w in novel_syls:
        base_uni_bo[w] = 0.0

    # Stream base ARPA 2-grams & 3-grams: store ONLY entries belonging to active Dharma contexts!
    print("[3/4] Interpolating ARPA 2-grams & 3-grams with exact backoff renormalization...")
    active_bi_base: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    # We also need P_new(w2 | w1) for active trigram backoff suffixes (w2 -> w3)!
    needed_bi_contexts = set(dh_bi.keys()) | {h[1] for h in dh_tri.keys()}
    needed_bi_base_bo: dict[str, float] = {w1: base_uni_bo.get(w1, 0.0) for w1 in needed_bi_contexts}
    active_tri_base: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    passthrough_bi_count = 0
    passthrough_tri_count = 0

    section = 0
    with open(BASE_ARPA, encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if line == "\\2-grams:":
                section = 2
                continue
            if line == "\\3-grams:":
                section = 3
                continue
            if line == "\\end\\":
                break
            if section == 2:
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                w1, w2 = parts[1].split(" ")
                bo = float(parts[2]) if len(parts) >= 3 else 0.0
                if w1 in needed_bi_contexts or (w1, w2) in dh_tri:
                    active_bi_base[w1][w2] = (float(parts[0]), bo)
                if w1 not in dh_bi and (w1, w2) not in dh_tri:
                    passthrough_bi_count += 1
            elif section == 3:
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                w1, w2, w3 = parts[1].split(" ")
                if (w1, w2) in dh_tri:
                    active_tri_base[(w1, w2)][w3] = float(parts[0])
                else:
                    passthrough_tri_count += 1

    # Compute exact interpolated 2-grams and new unigram backoff weights!
    new_uni_bo = dict(base_uni_bo)
    interp_bi: dict[str, dict[str, tuple[float, float]]] = {}

    all_special_w1 = set(dh_bi.keys()) | {h[0] for h in dh_tri.keys()} | needed_bi_contexts
    for w1 in all_special_w1:
        base_children = active_bi_base.get(w1, {})
        dh_ctr = dh_bi.get(w1)
        if not dh_ctr:
            # Keep base explicit conditional probs, but recompute bo(w1) so sum with new_uni_p == 1.0!
            sum_base_exp = sum(10.0 ** lp for lp, _ in base_children.values())
            sum_lower_exp = sum(new_uni_p.get(w2, 0.0) for w2 in base_children)
            rem_num = max(1e-9, 1.0 - sum_base_exp)
            rem_den = max(1e-9, 1.0 - sum_lower_exp)
            new_uni_bo[w1] = to_log10(rem_num / rem_den)
            interp_bi[w1] = dict(base_children)
            continue

        c_tot = sum(dh_ctr.values())
        lam = min(0.22, c_tot / (c_tot + 25.0))
        all_w2 = set(base_children.keys()) | set(dh_ctr.keys())
        b_bo = 10.0 ** base_uni_bo.get(w1, 0.0)
        # Base probability for every w2 in all_w2
        p_b_map: dict[str, float] = {}
        for w2 in all_w2:
            if w2 in base_children:
                p_b_map[w2] = 10.0 ** base_children[w2][0]
            else:
                p_u_old = 10.0 ** base_uni_logp[w2] if w2 in base_uni_logp else 1e-8
                p_b_map[w2] = b_bo * p_u_old

        sum_b_exp = sum(p_b_map.values())
        if sum_b_exp >= 0.999999:
            scale = 0.9999 / sum_b_exp
            for w2 in p_b_map:
                p_b_map[w2] *= scale
            sum_b_exp = sum(p_b_map.values())

        out_children: dict[str, tuple[float, float]] = {}
        for w2 in all_w2:
            p_d = dh_ctr.get(w2, 0) / c_tot
            p_new = (1.0 - lam) * p_b_map[w2] + lam * p_d
            old_bo2 = base_children[w2][1] if w2 in base_children else 0.0
            out_children[w2] = (to_log10(p_new), old_bo2)

        rem_mass = max(1e-9, (1.0 - lam) * (1.0 - sum_b_exp))
        denom_lower = max(1e-9, 1.0 - sum(new_uni_p.get(w2, 0.0) for w2 in all_w2))
        new_uni_bo[w1] = to_log10(rem_mass / denom_lower)
        interp_bi[w1] = out_children

    def get_p_bi_new(w1: str, w2: str) -> float:
        ch = interp_bi.get(w1)
        if ch and w2 in ch:
            return 10.0 ** ch[w2][0]
        bo1 = 10.0 ** new_uni_bo.get(w1, 0.0)
        return bo1 * new_uni_p.get(w2, 1e-9)

    # Compute exact interpolated 3-grams and update bigram backoff weights!
    interp_tri: dict[tuple[str, str], dict[str, float]] = {}
    for (w1, w2), dh_ctr in dh_tri.items():
        # Ensure (w1, w2) exists as an explicit bigram so its backoff weight can be stored!
        if w1 not in interp_bi:
            interp_bi[w1] = dict(active_bi_base.get(w1, {}))
        if w2 not in interp_bi[w1]:
            p2 = get_p_bi_new(w1, w2)
            interp_bi[w1][w2] = (to_log10(p2), 0.0)
            # Re-adjust new_uni_bo[w1] slightly for the newly promoted explicit bigram
            sum_exp = sum(10.0 ** lp for lp, _ in interp_bi[w1].values())
            if sum_exp < 0.999999:
                denom_l = max(1e-9, 1.0 - sum(new_uni_p.get(x, 0.0) for x in interp_bi[w1]))
                new_uni_bo[w1] = to_log10((1.0 - sum_exp) / denom_l)

        base_tri_children = active_tri_base.get((w1, w2), {})
        old_lp2, old_bo2 = interp_bi[w1][w2]
        b_bo2 = 10.0 ** old_bo2
        c_tot = sum(dh_ctr.values())
        lam = min(0.25, c_tot / (c_tot + 20.0))
        all_w3 = set(base_tri_children.keys()) | set(dh_ctr.keys())

        p_b3_map: dict[str, float] = {}
        for w3 in all_w3:
            if w3 in base_tri_children:
                p_b3_map[w3] = 10.0 ** base_tri_children[w3]
            else:
                p_b3_map[w3] = b_bo2 * get_p_bi_new(w2, w3)

        sum_b3 = sum(p_b3_map.values())
        if sum_b3 >= 0.999999:
            scale = 0.9999 / sum_b3
            for w3 in p_b3_map:
                p_b3_map[w3] *= scale
            sum_b3 = sum(p_b3_map.values())

        tri_out: dict[str, float] = {}
        for w3 in all_w3:
            p_d3 = dh_ctr.get(w3, 0) / c_tot
            p_new3 = (1.0 - lam) * p_b3_map[w3] + lam * p_d3
            tri_out[w3] = to_log10(p_new3)
        interp_tri[(w1, w2)] = tri_out

        rem_mass3 = max(1e-9, (1.0 - lam) * (1.0 - sum_b3))
        denom_l3 = max(1e-9, 1.0 - sum(get_p_bi_new(w2, w3) for w3 in all_w3))
        new_bo2 = to_log10(rem_mass3 / denom_l3)
        interp_bi[w1][w2] = (old_lp2, new_bo2)

    # Count exact totals for ARPA header
    # Note: interp_bi contains `all_special_w1`; passthrough_bi should exclude `w1 in interp_bi`!
    # Re-count passthrough cleanly while writing or pre-count:
    special_w1_set = set(interp_bi.keys())
    special_tri_set = set(interp_tri.keys())

    bi_passthrough = 0
    tri_passthrough = 0
    section = 0
    with open(BASE_ARPA, encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line == "\\2-grams:":
                section = 2
                continue
            if line == "\\3-grams:":
                section = 3
                continue
            if line == "\\end\\":
                break
            if section == 2 and "\t" in line:
                w1, _ = line.split("\t")[1].split(" ")
                if w1 not in special_w1_set:
                    bi_passthrough += 1
            elif section == 3 and "\t" in line:
                w1, w2, _ = line.split("\t")[1].split(" ")
                if (w1, w2) not in special_tri_set:
                    tri_passthrough += 1

    n1_total = len(new_uni_logp)
    n2_total = bi_passthrough + sum(len(ch) for ch in interp_bi.values())
    n3_total = tri_passthrough + sum(len(ch) for ch in interp_tri.values())
    print(f"      Final N-gram counts: 1-gram={n1_total:,}, 2-gram={n2_total:,}, 3-gram={n3_total:,}")

    # Write interpolated ARPA and compile binary trie
    print("[4/4] Writing interpolated ARPA & compiling binary trie...")
    with open(OUT_ARPA, "w", encoding="utf-8") as out:
        out.write("\\data\\\n")
        out.write(f"ngram 1={n1_total}\n")
        out.write(f"ngram 2={n2_total}\n")
        out.write(f"ngram 3={n3_total}\n\n")

        out.write("\\1-grams:\n")
        for w in ["<unk>", "<s>", "</s>"] + sorted(x for x in new_uni_logp if x not in {"<unk>", "<s>", "</s>"}):
            if w in new_uni_logp:
                bo = new_uni_bo.get(w, 0.0)
                out.write(f"{new_uni_logp[w]:.6f}\t{w}\t{bo:.6f}\n")

        out.write("\n\\2-grams:\n")
        section = 0
        with open(BASE_ARPA, encoding="utf-8", errors="ignore") as f:
            for raw in f:
                line = raw.rstrip("\r\n")
                if line == "\\2-grams:":
                    section = 2
                    continue
                if line == "\\3-grams:":
                    break
                if section == 2 and "\t" in line:
                    w1, _ = line.split("\t")[1].split(" ")
                    if w1 not in special_w1_set:
                        out.write(line + "\n")
        for w1 in sorted(interp_bi.keys()):
            for w2, (lp, bo) in sorted(interp_bi[w1].items()):
                out.write(f"{lp:.6f}\t{w1} {w2}\t{bo:.6f}\n")

        out.write("\n\\3-grams:\n")
        section = 0
        with open(BASE_ARPA, encoding="utf-8", errors="ignore") as f:
            for raw in f:
                line = raw.rstrip("\r\n")
                if line == "\\3-grams:":
                    section = 3
                    continue
                if line == "\\end\\":
                    break
                if section == 3 and "\t" in line:
                    w1, w2, _ = line.split("\t")[1].split(" ")
                    if (w1, w2) not in special_tri_set:
                        out.write(line + "\n")
        for (w1, w2) in sorted(interp_tri.keys()):
            for w3, lp in sorted(interp_tri[(w1, w2)].items()):
                out.write(f"{lp:.6f}\t{w1} {w2} {w3}\n")

        out.write("\n\\end\\\n")

    subprocess.run([str(BUILD_BINARY), "trie", str(OUT_ARPA), str(OUT_BIN)], check=True)
    clean_unigrams = sorted(w for w in new_uni_logp if not (w.startswith("<") and w.endswith(">")))
    OUT_UNIGRAMS.write_text("\n".join(clean_unigrams), encoding="utf-8")
    OUT_ARPA.unlink(missing_ok=True)
    print(f"SUCCESS! Built {OUT_BIN} ({OUT_BIN.stat().st_size / 1e6:.1f} MB) and {len(clean_unigrams):,} unigrams.")


if __name__ == "__main__":
    build_dharma_kenlm()
