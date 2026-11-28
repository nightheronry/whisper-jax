"""Local Scripture RAG for《菩提道次第廣論》(Lamrim Chenmo) and《修心日光》(Lojong Sunlight).

Provides:
1. Calibrated 560-page full-text retrieval over 法尊法師《菩提道次第廣論》(CBETA B0067, 24 Juans),
   automatically cached under `.cache/scriptures/lamrim_b0067_24juans.json`.
2. Structured bilingual (Tibetan + Traditional Chinese) root verses, outlines, and citations
   for《修心日光 / 修心七義論》(བློ་སྦྱོང་ཉི་མའི་འོད་ཟེར / བློ་སྦྱོང་དོན་བདུན་མ) and Lamrim chapters.
3. Automatic reference inference from audio filenames (e.g. `900609a_P015.mp3`,
   `911019A_p084.mp3`, `修心日光--15-p10-3~p10-5.mp3`).
4. Dynamic Traditional Chinese Buddhist `initial_prompt` extraction for Mandarin ASR anchors.
"""

from __future__ import annotations

from functools import lru_cache
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTURE_CACHE_DIR = ROOT_DIR / ".cache" / "scriptures"
LAMRIM_CBETA_JSON = SCRIPTURE_CACHE_DIR / "lamrim_b0067_24juans.json"

# Anchor phrases mapping 福智版 560-page pagination to exact character positions in B0067 main body
LAMRIM_PAGE_ANCHORS: list[tuple[int, str]] = [
    (1, "俱胝圓滿妙善所生身"),
    (15, "由聞知諸法"),
    (23, "道之根本親近知識軌理"),
    (34, "菩提道次第廣論卷二"),
    (41, "修習軌理"),
    (59, "於有暇身勸取心要"),
    (66, "菩提道次第廣論卷三"),
    (73, "先遮止非福"),
    (77, "未修念死所有過患"),
    (80, "人中勇識如初夜"),
    (81, "現有老病死作害"),
    (85, "思惟死後當生惡趣"),
    (94, "菩提道次第廣論卷四"),
    (98, "歸依三寶"),
    (117, "深信業果"),
    (125, "菩提道次第廣論卷五"),
    (152, "菩提道次第廣論卷六"),
    (178, "菩提道次第廣論卷七"),
    (203, "菩提道次第廣論卷八"),
    (228, "菩提道次第廣論卷九"),
    (255, "菩提道次第廣論卷十"),
    (285, "菩提道次第廣論卷十一"),
    (310, "菩提道次第廣論卷十二"),
    (334, "菩提道次第廣論卷十三"),
    (358, "菩提道次第廣論卷十四"),
    (382, "菩提道次第廣論卷十五"),
    (405, "菩提道次第廣論卷十六"),
    (430, "菩提道次第廣論卷十七"),
    (452, "菩提道次第廣論卷十八"),
    (472, "菩提道次第廣論卷十九"),
    (494, "菩提道次第廣論卷二十"),
    (516, "菩提道次第廣論卷二十一"),
    (527, "菩提道次第廣論卷二十二"),
    (538, "菩提道次第廣論卷二十三"),
    (549, "菩提道次第廣論卷二十四"),
]

# Bilingual Tibetan-Chinese chapter supplements for Lamrim page ranges
LAMRIM_TIBETAN_SUPPLEMENTS: list[tuple[int, int, str]] = [
    (
        1,
        22,
        """【藏漢雙語核心名相與引文（道前基礎：歸敬頌、造者殊勝、法殊勝、聽聞軌理）】
- 歸敬頌：ན་མོ་གུ་རུ་མཉྫུ་གྷོ་ཥཱ་ཡ།（南無姑如曼殊廓喀耶／敬禮尊重妙音）
- 造者殊勝（མཛད་པ་པོ་ཆེ་བའི་ཡོན་ཏན）、法殊勝（ཆོས་ཀྱི་ཆེ་བའི་ཡོན་ཏན）、如何講聞二種殊勝相應正法（ཆོས་ཇི་ལྟར་ཉན་བཤད་བྱ་བའི་ཚུལ）
- 思惟聞法勝利（ཐོས་པའི་ཕན་ཡོན）：《聽聞集》（ཐོས་པའི་ཚོམས）ཐོས་པས་ཆོས་རྣམས་ཤེས་པར་འགྱུར། །ཐོས་པས་སྡིག་པ་ལྡོག་པར་བྱེད། །ཐོས་པས་དོན་མེད་སྤོང་བར་བྱེད། །ཐོས་པས་མྱ་ངན་འདས་པ་འཐོབ། །（由聞知諸法，由聞遮諸惡，由聞斷無義，由聞得涅槃）
- 斷器三過（སྣོད་ཀྱི་སྐྱོན་གསུམ）：覆器（ཁ་སྦུབ་པ）、垢器／不淨器（དྲི་མ་ཅན）、漏器（ཞབས་རྡོལ་བ）；依六種想（འདུ་ཤེས་དྲུག）：病者想（ནད་པའི་འདུ་ཤེས）、醫者想（སྨན་པའི་འདུ་ཤེས）、藥物想（སྨན་གྱི་འདུ་ཤེས）、療病想（ནད་འཚོ་བའི་འདུ་ཤེས）。""",
    ),
    (
        23,
        65,
        """【藏漢雙語核心名相與引文（依止善知識、修習軌理、暇滿難得）】
- 親近善知識（དགེ་བའི་བཤེས་གཉེན་བསྟེན་པ）、意樂親近（བསམ་པས་བསྟེན་ཚུལ）、加行親近（སྦྱོར་བས་བསྟེན་ཚུལ）、九心（སེམས་དགུ）、修信為根本（དད་པ་རྩ་བ）
- 加行六法（སྦྱོར་བའི་ཆོས་དྲུག）、普賢七支供（ཡན་ལག་བདུན་པ）、觀察修（དཔྱད་སྒོམ）與止住修（འཇོག་སྒོམ）
- 八無暇（མི་ཁོམ་པ་བརྒྱད）、十圓滿（འབྱོར་པ་བཅུ：五自圓滿 རང་འབྱོར་ལྔ、五他圓滿 གཞན་འབྱོར་ལྔ）、十八暇滿（དལ་འབྱོར་བཅོ་བརྒྱད）。""",
    ),
    (
        66,
        93,
        """【藏漢雙語核心名相與引文（三士道總建立、共下士道：念死無常、三惡趣苦）】
- 三士道（སྐྱེས་བུ་གསུམ་གྱི་ལམ་གྱི་རིམ་པ）：共下士（སྐྱེས་བུ་ཆུང་ངུ་དང་ཐུན་མོང་བ）、共中士（སྐྱེས་བུ་འབྲིང་དང་ཐུན་མོང་བ）、上士（སྐྱེས་བུ་ཆེན་པོ）；增上生（མངོན་པར་མཐོ་བ）與決定勝（ངེས་ལེགས）
- 聖天《四百論》（བཞི་བརྒྱ་པ）：བསོད་ནམས་མིན་པ་དང་པོར་བཟློག །བར་དུ་བདག་ནི་བཟློག་པ་དང་། །ཐ་མར་ལྟ་ཞིག་ཀུན་བཟློག་ནས། །དེ་ལྟར་ཤེས་དེ་མཁས་པ་ཡིན། །
- 根本三乘與金剛乘：སངས་རྒྱས་ལས་ཀྱང་དཀོན་པའི་རྡོ་རྗེ་ཐེག་པ། དངོས་གྲུབ་གཉིས་ཀྱི་གཏེར་གྱུར་ཟབ་མོའི་དོན།
- 念死三根本九因相三決斷：思惟決定死（ངེས་པར་འཆི་བ）、死無定期（ནམ་འཆི་ངེས་མེད）、死時除法餘無益（འཆི་བའི་ཚེ་ཆོས་མ་གཏོགས་གཞན་གང་གིས་ཀྱང་མི་ཕན་པ）；一切有為法皆無常（འདུས་བྱས་ཆོས་རྣམས་མཐའ་དག་མི་གནས་པ）；《本生論》（སྐྱེས་རབས）、死主（འཆི་བདག）。""",
    ),
    (
        94,
        152,
        """【藏漢雙語核心名相與引文（共下士道：皈依三寶、深信業果、四力懺悔）】
- 皈依三寶（དཀོན་མཆོག་གསུམ་ལ་སྐྱབས་སུ་འགྲོ་བ）、知功德知差別自受許不言有餘（ཡོན་ཏན་ཤེས་པ། ཁྱད་པར་ཤེས་པ། ཁས་བླངས་པ། གཞན་དུ་མི་སྨྲ་བ）
- 業果四理（ལས་འབྲས）：業決定理（ལས་ངེས་པ）、業增長廣大（ལས་འཕེལ་ཆེ་བ）、未造不遇（མ་བྱས་པ་དང་མི་འཕྲད་པ）、已造不失（བྱས་པ་ཆུད་མི་ཟ་བ）
- 十不善業道（མི་དགེ་བ་བཅུ）、異熟果（རྣམ་སྨིན་གྱི་འབྲས་བུ）、等流果（རྒྱུ་མཐུན་གྱི་འབྲས་བུ）、增上果（བདག་པོའི་འབྲས་བུ）、四力對治（སྟོབས་བཞི）。""",
    ),
    (
        153,
        202,
        """【藏漢雙語核心名相與引文（共中士道：希求解脫、苦集十二緣起）】
- 出離心（ངེས་འབྱུང་གི་བློ）、四聖諦（འཕགས་པའི་བདེན་པ་བཞི）、八苦（སྡུག་བསྔལ་བརྒྱད）、六苦（སྡུག་བསྔལ་དྲུག）、三苦（སྡུག་བསྔལ་གསུམ：苦苦、壞苦、行苦 འདུ་བྱེད་ཀྱི་སྡུག་བསྔལ）
- 煩惱（ཉོན་མོངས）、薩迦耶見／壞聚見（འཇིག་ཚོགས་ལ་ལྟ་བ）、十二緣起（རྟེན་འབྲེལ་ཡན་ལག་བཅུ་གཉིས）、三學（བསླབ་པ་གསུམ）。""",
    ),
    (
        203,
        333,
        """【藏漢雙語核心名相與引文（上士道：菩提心、七重因果、自他相換、六度四攝）】
- 大乘發菩提心（ཐེག་པ་ཆེན་པོའི་བྱང་ཆུབ་ཀྱི་སེམས）、七重因果（རྒྱུ་འབྲས་མན་ངག་བདུན：知母、念恩、報恩、悅意慈、大悲、增上意樂 ལྷག་བསམ、菩提心）
- 自他相換（བདག་གཞན་མཉམ་བརྗེ）、願菩提心（སྨོན་པ་བྱང་ཆུབ་ཀྱི་སེམས）、行菩提心（འཇུག་པ་བྱང་ཆུབ་ཀྱི་སེམས）
- 六波羅蜜多（ཕ་རོལ་ཏུ་ཕྱིན་པ་དྲུག：布施 སྦྱིན་པ、持戒 ཚུལ་ཁྲིམས、忍辱 བཟོད་པ、精進 བརྩོན་འགྲུས、靜慮 བསམ་གཏན、般若 ཤེས་རབ）、四攝事（བསྡུ་བའི་དངོས་པོ་བཞི）。""",
    ),
    (
        334,
        560,
        """【藏漢雙語核心名相與引文（止觀章：奢摩他、毘鉢舍那）】
- 奢摩他／止（ཞི་གནས）、毘鉢舍那／觀（ལྷག་མཐོང）、止觀雙運（ཞི་ལྷག་ཟུང་འཇུག）
- 五過失（ཉེས་པ་ལྔ）、八斷行（འདུ་བྱེད་བརྒྱད）、九住心（སེམས་གནས་དགུ）、六力（སྟོབས་དྲུག）、四作意（ཡིད་བྱེད་བཞི）、沉沒（བྱིང་བ）與掉舉（རྒོད་པ）、輕安（ཤིན་སྦྱངས）
- 所破（དགག་བྱ）、諦實成立（བདེན་པར་གྲུབ་པ）、自性空（རང་བཞིན་གྱིས་སྟོང་པ）、緣起性空（རྟེན་འབྱུང་སྟོང་ཉིད）、二諦（བདེན་པ་གཉིས）。""",
    ),
]

# Structured《修心日光》(བློ་སྦྱོང་ཉི་མའི་འོད་ཟེར) bilingual sections mapped to Taiwan lecture pagination
LOJONG_SUNLIGHT_SECTIONS: list[tuple[int, int, str]] = [
    (
        1,
        7,
        """【《修心日光》（བློ་སྦྱོང་ཉི་མའི་འོད་ཟེར）霍敦・虛空祥尊者（ཧོར་སྟོན་ནམ་མཁའ་དཔལ）著・傳承與教授殊勝（約 p.1~p.7）】
- 根本頌：甘露藏口訣，從金洲傳來（གསེར་གླིང་ནས་བརྒྱུད་བདུད་རྩིའི་བཅུད）；如金剛日樹，應知教義等，此五濁橫流，轉為菩提道（རྡོ་རྗེ་ཉི་མ་ཤིང་ལྟ་བུ། །དུས་ངན་ལྔ་བདོ་བྱང་ཆུབ་ལམ་དུ་བསྒྱུར།）。
- 傳承祖師：釋迦牟尼佛 → 彌勒／文殊 → 無著／龍樹 → 金洲大師（གསེར་གླིང་པ་ཆོས་ཀྱི་གྲགས་པ）→ 阿底峽尊者（ཇོ་བོ་རྗེ་ཨ་ཏི་ཤ）→ 仲敦巴（འབྲོམ་སྟོན་པ）→ 波朵瓦（པོ་ཏོ་བ）→ 霞惹瓦（ཤ་ར་བ）→ 切喀瓦大師（འཆད་ཁ་བ་ཡེ་ཤེས་རྡོ་རྗེ，造《修心七義論》བློ་སྦྱོང་དོན་བདུན་མ）。""",
    ),
    (
        8,
        9,
        """【《修心日光》第一義：開示修心加行基礎法・加行六法與座上正修軌理（約 p.8~p.9）】
- 根本頌：初學諸加行（དང་པོར་སྔོན་འགྲོ་དག་ལ་བསླབ།）。
- 加行六法（སྦྱོར་བའི་ཆོས་དྲུག）與普賢七支供（བཟང་སྤྱོད་ཡན་ལག་བདུན་པ）：
  - 禮敬、供養、懺悔、隨喜（རྗེས་སུ་ཡི་རང་）：《普賢行願品》（བཟང་སྤྱོད་སྨོན་ལམ）ཕྱོགས་བཅུའི་རྒྱལ་བ་ཀུན་དང་སངས་རྒྱས་སྲས། །རང་རྒྱལ་རྣམས་དང་སློབ་དང་མི་སློབ་དང་། །འགྲོ་བ་ཀུན་གྱི་བསོད་ནམས་གང་ལ་ཡང་། །དེ་དག་ཀུན་གྱི་རྗེས་སུ་བདག་ཡི་རང་། །（十方一切諸眾生，二乘有學及無學，一切如來與菩薩，所有功德皆隨喜）
  - 請轉法輪、請佛住世、普皆迴向（བསྔོ་བ）。
- 座上修持所緣軌理：所緣次第與數量不亂（དམིགས་པ་རྣམས་ཀྱི་གོ་རིམ་དང་གྲངས་མ་འཁྲུགས་པ）、心識明了（རིག་པ་གསལ་ཞིང་）、離沉沒與睡眠昏沉（བྱིང་བ་དང་གཉིད་རྨུགས་ཀྱི་དབང་དུ་མ་སོང་བ）、不隨散亂掉舉轉（རྣམ་གཡེང་དང་རྒོད་པའི་དབང་དུ་མི་འཕྲོ་བ）。""",
    ),
    (
        10,
        13,
        """【《修心日光》第一義：前行思惟暇滿難得大義・念死無常（約 p.10~p.13）】
- 暇滿人身大義（དལ་འབྱོར་དོན་ཆེ་བ）：八無暇（དལ་བ་བརྒྱད）、十圓滿（འབྱོར་པ་བཅུ）；成辦增上生（མངོན་པར་མཐོ་བ）與究竟決定勝（མཐར་ཐུག་ངེས་ལེགས）、三菩提之所依，一般而言為人（བྱང་ཆུབ་གསུམ་བསྒྲུབ་པའི་རྟེན་ལ་སྤྱིར་མི），尤以我等南贍部洲人（རང་ཅག་འཛམ་བུ་གླིང་པ）於顯密教典（མདོ་སྔགས་ཀྱི་གཞུང་ཀུན）皆讚為修解脫道之最勝所依；佛果三十二相（མཚན་བཟང་པོ་སུམ་ཅུ་རྩ་གཉིས）、八十種好（དཔེ་བྱད་བཟང་པོ་བརྒྱད་ཅུ）。
- 寂天菩薩《入菩薩行論》（ཞི་བ་ལྷའི་སྤྱོད་འཇུག）引證：
  - དལ་འབྱོར་འདི་ནི་རྙེད་པར་ཤིན་ཏུ་དཀའ། །སྐྱེས་བུའི་དོན་སྒྲུབ་ཐོབ་པར་གྱུར་པ་ལ། །གལ་ཏེ་འདི་ལ་ཕན་པ་མ་བསྒྲུབས་ན། །ཕྱིས་འདི་ཡང་དག་འབྱོར་པར་ག་ལ་འགྱུར། །（此暇滿難得，既得能成利，倘若不修利，後何得此身）
  - འདི་འདྲའི་དལ་བ་རྙེད་ནས་ནི། །བདག་གིས་དགེ་གོམས་མ་བྱས་ན། །འདི་ལས་བསླུས་པ་གཞན་མེད་དེ། །འདི་ལས་རྨོངས་པའང་གཞན་མེད་དོ། །（若得此暇滿，我未修善法，自欺莫勝此，亦無過此愚）
  - གལ་ཏེ་བདག་གིས་དེ་རྟོགས་ནས། །རྨོངས་པས་ཕྱིས་ཀྱང་སྒྱིད་ལུག་ན། །འཆི་བར་འགྱུར་བའི་དུས་ཀྱི་ཚེ། །མྱ་ངན་ཆེན་པོ་ལྡང་བར་འགྱུར། །（若我解是已，愚故乃退屈，至臨命終時，定起大憂惱）
- 阿闍黎聖勇／馬鳴菩薩（སློབ་དཔོན་དཔའ་བོ）《本生論》／《離憂書》引證：
  - གང་ཞིག་དགེ་བས་ཕྱུག་པའི་མི། །བསྐལ་པ་གྲངས་མེད་ཀྱིས་ཐོབ་ནས། །（若人富善法，無量劫乃得……）""",
    ),
    (
        14,
        60,
        """【《修心日光》第二至七義：正行修菩提心・轉惡緣為道用・修心誓言與學處（約 p.14 以後）】
- 第二義・正行修菩提心（དངོས་གཞི་བྱང་ཆུབ་ཀྱི་སེམས་སྦྱོང་བ）：
  - 勝義菩提心：諸法觀如夢（ཆོས་རྣམས་རྨི་ལམ་ལྟ་བུར་བསམ）、觀無生心性（མ་སྐྱེས་རིག་པའི་གཤིས་ལ་དཔྱད）、對治亦自解（གཉེན་པོ་ཉིད་ཀྱང་རང་སར་གྲོལ）、道體住賴耶（ལམ་གྱི་ངོ་བོ་ཀུན་གཞིའི་ངང་ལ་བཞག）、座間如幻化（ཐུན་མཚམས་སྒྱུ་མའི་སྐྱེས་བུ་བྱ）。
  - 世俗菩提心（ཀུན་རྫོབ་བྱང་ཆུབ་ཀྱི་སེམས）：取捨乘風息（གཏོང་ལེན་གཉིས་པོ་སྤེལ་མར་སྦྱང་། དེ་གཉིས་རླུང་ལ་བསྐྱོན་པར་བྱ）、自他相換（བདག་གཞན་བརྗེ་བ）、我愛執（བདག་གཅེས་འཛིན）乃一切衰損之門、他愛執（གཞན་གཅེས་འཛིན）乃一切功德之本、虧損失敗自取受，利益勝利奉獻他（ཁེ་དང་རྒྱལ་ཁ་གཞན་ལ་སྦྱིན། གྱོང་དང་ཕམ་ཁ་རང་གིས་བླངས）。
- 第三義・惡緣轉為菩提道（རྐྱེན་ངན་བྱང་ཆུབ་ཀྱི་ལམ་དུ་བསྒྱུར་བ）：眾罪歸於一（ཉེས་པ་ཀུན་གྱི་གཅིག་ལ་བདའ）、於眾修大恩（ཀུན་ལ་བཀའ་དྲིན་ཆེ་བར་བསྒོམ）、四加行勝方便（སྦྱོར་བ་བཞི་ལྡན་ཐབས་ཀྱི་མཆོག：積集資糧、淨治罪障、施魔食子、供護法）。
- 第四至七義：攝為一生修持・五力（སྟོབས་ལྔ：白法種子力、串習力、牽引力、破斥力、發願力）、修心純熟之量（ཆོས་ཀུན་དགོས་པ་གཅིག་ཏུ་འདུས）、修心三昧耶誓言（བློ་སྦྱོང་གི་དམ་ཚིག）、修心學處（བློ་སྦྱོང་གི་བསླབ་བྱ）。""",
    ),
]


class _CBETACleanParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.skip = 0
        self.buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ad = dict(attrs)
        cls = ad.get("class") or ""
        if tag == "span" and cls == "lb":
            self.skip += 1
        elif tag in ("p", "div") and "head" in cls:
            self.buf.append("\n## ")
        elif tag in ("p", "lg"):
            self.buf.append("\n")
        elif tag == "l":
            self.buf.append("　")

    def handle_endtag(self, tag: str) -> None:
        if tag == "span" and self.skip > 0:
            self.skip -= 1

    def handle_data(self, data: str) -> None:
        if self.skip == 0:
            self.buf.append(data)


def ensure_lamrim_cbeta_corpus() -> Path | None:
    """Returns path to cached 24-Juan CBETA B0067 JSON, downloading once if needed."""
    if LAMRIM_CBETA_JSON.exists():
        return LAMRIM_CBETA_JSON
    try:
        SCRIPTURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        juans = []
        for j in range(1, 25):
            url = f"https://cbdata.dila.edu.tw/stable/juans?work=B0067&juan={j}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                html = json.loads(resp.read().decode("utf-8"))["results"][0]
            parser = _CBETACleanParser()
            parser.feed(html)
            clean = re.sub(r"[ \t]+", " ", "".join(parser.buf))
            clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
            juans.append({"juan": j, "text": clean, "char_len": len(clean)})
        LAMRIM_CBETA_JSON.write_text(json.dumps(juans, ensure_ascii=False, indent=2), encoding="utf-8")
        return LAMRIM_CBETA_JSON
    except Exception as e:
        print(f"[WARN] Could not auto-download CBETA Lamrim B0067 corpus ({e}).")
        return None


@lru_cache(maxsize=1)
def _load_calibrated_lamrim_body() -> tuple[str, list[tuple[float, int]]] | None:
    path = ensure_lamrim_cbeta_corpus()
    if not path or not path.exists():
        return None
    juans = json.loads(path.read_text(encoding="utf-8"))
    parts: list[str] = []
    for j in juans:
        txt = j["text"]
        if j["juan"] == 1:
            idx = txt.find("敬禮尊重妙音")
            if idx > 0:
                txt = txt[idx:]
        parts.append(txt)
    body = "\n\n".join(parts)

    # Build monotonic (page_num, char_offset) calibration knots
    knots: list[tuple[float, int]] = []
    last_pos = 0
    for pg, phrase in LAMRIM_PAGE_ANCHORS:
        pos = body.find(phrase, last_pos)
        if pos == -1:
            pos = body.find(phrase)
        if pos >= last_pos:
            knots.append((float(pg), pos))
            last_pos = pos
    if not knots or knots[0][0] > 1.0:
        knots.insert(0, (1.0, 0))
    if knots[-1][0] < 560.0:
        knots.append((560.0, len(body)))
    return body, knots


def _page_to_char_offset(page: float, knots: list[tuple[float, int]], total_len: int) -> int:
    if page <= knots[0][0]:
        return knots[0][1]
    if page >= knots[-1][0]:
        return knots[-1][1]
    for i in range(len(knots) - 1):
        p0, c0 = knots[i]
        p1, c1 = knots[i + 1]
        if p0 <= page <= p1:
            if p1 == p0:
                return c0
            ratio = (page - p0) / (p1 - p0)
            return min(total_len, max(0, int(c0 + ratio * (c1 - c0))))
    return total_len


def retrieve_lamrim_page_window(
    start_page: int,
    end_page: int | None = None,
    margin_pages: float = 1.5,
    max_chars: int = 2400,
) -> str:
    """Retrieves exact 法尊法師《菩提道次第廣論》text + bilingual glossary for a page/range."""
    lo = max(1, int(start_page))
    hi = max(lo, int(end_page if end_page is not None else lo))

    sections: list[str] = []
    for s_lo, s_hi, supp in LAMRIM_TIBETAN_SUPPLEMENTS:
        if not (hi < s_lo or lo > s_hi):
            sections.append(supp.strip())

    loaded = _load_calibrated_lamrim_body()
    if loaded is not None:
        body, knots = loaded
        c_start = _page_to_char_offset(max(1.0, lo - margin_pages), knots, len(body))
        c_end = _page_to_char_offset(min(560.0, hi + margin_pages + 0.8), knots, len(body))
        # Snap to clean paragraph/sentence boundaries
        nl_before = body.rfind("\n", max(0, c_start - 200), c_start + 1)
        if nl_before != -1:
            c_start = nl_before + 1
        nl_after = body.find("\n", c_end, min(len(body), c_end + 250))
        if nl_after != -1:
            c_end = nl_after
        excerpt = body[c_start:c_end].strip()
        if len(excerpt) > max_chars:
            # Center around target page midpoint
            mid_char = _page_to_char_offset(0.5 * (lo + hi), knots, len(body))
            half = max_chars // 2
            s_cut = max(c_start, mid_char - half)
            e_cut = min(len(body), s_cut + max_chars)
            excerpt = body[s_cut:e_cut].strip()
        page_label = f"第 {lo} 頁" if lo == hi else f"第 {lo}~{hi} 頁"
        sections.append(f"【法尊法師譯《菩提道次第廣論》{page_label}鄰近原文檢索】：\n{excerpt}")

    return "\n\n".join(sections).strip()


def retrieve_lojong_sunlight_reference(page_hint: int | None = None, raw_hint: str = "") -> str:
    """Retrieves structured bilingual Tibetan-Chinese reference for《修心日光》(Lojong Sunlight)."""
    header = (
        f"本堂課進度：《修心日光》（བློ་སྦྱོང་ཉི་མའི་འོད་ཟེར）"
        + (f"（進度標記：{raw_hint}）" if raw_hint else (f"第 {page_hint} 頁附近" if page_hint else ""))
    )
    matched: list[str] = [header]
    if page_hint is not None:
        for s_lo, s_hi, content in LOJONG_SUNLIGHT_SECTIONS:
            # Include current section plus adjacent preceding section for review context
            if (s_lo - 2) <= page_hint <= (s_hi + 1):
                matched.append(content.strip())
    if len(matched) == 1:
        # Fallback: include core overview sections
        for _, _, content in LOJONG_SUNLIGHT_SECTIONS[:3]:
            matched.append(content.strip())
    return "\n\n".join(matched).strip()


def infer_reference_from_audio_path(audio_path: str | Path) -> str | None:
    """Automatically infers《修心日光》or《廣論》page/section reference from an audio filename."""
    stem = Path(audio_path).stem
    # 1. Check for《修心日光》or Lojong filenames, e.g. "修心日光--15-p10-3~p10-5" or "修心日光--14-p-10~p10-3"
    if "修心日光" in stem or "修心七義" in stem or "lojong" in stem.lower():
        m_pg = re.search(r"[pP][-_\s]*0*(\d+)", stem)
        pg = int(m_pg.group(1)) if m_pg else None
        m_span = re.search(r"([pP][-_\d~～pP]+)", stem)
        span_hint = m_span.group(1) if m_span else stem
        return retrieve_lojong_sunlight_reference(page_hint=pg, raw_hint=span_hint)

    # 2. Check for Lamrim page patterns in filename, e.g. "900609a_P015", "910928B_p081", "p79-81"
    m_range = re.search(r"(?:^|[_\-\s])[pP]0*(\d{1,3})\s*[~～\-]\s*[pP]?0*(\d{1,3})(?:$|[_\-\s.])", stem)
    if m_range:
        return f"p{int(m_range.group(1))}-{int(m_range.group(2))}"

    m_single = re.search(r"(?:^|[_\-\s])[pP]0*(\d{1,3})(?:$|[_\-\s.])", stem)
    if m_single:
        pg = int(m_single.group(1))
        if 1 <= pg <= 560:
            return str(pg)
    return None


def build_zh_anchor_initial_prompt(reference_text: str = "", max_chars: int = 240) -> str:
    """Builds a compact Traditional Chinese Buddhist hotword prompt for Mandarin ASR anchors.

    Helps Whisper spell Dharma terms (暇滿、三士道、決定勝、聖勇、奢摩他…) in accurate Traditional Chinese.
    """
    base_terms = [
        "菩提道次第廣論",
        "宗喀巴大師",
        "阿底峽尊者",
        "格西",
        "師尊",
        "根本科判",
        "暇滿人身",
        "三士道",
        "增上生",
        "決定勝",
        "菩提心",
        "饒益有情",
        "自他相換",
        "多聞思惟修習",
        "念死無常",
        "業果",
        "解脫",
        "佛果位",
        "空性",
    ]
    dynamic_terms: list[str] = []
    if reference_text:
        # Extract《…》titles and Chinese terms preceding Tibetan parentheses `中文（བོད་ཡིག）`
        for title in re.findall(r"《([^》]{2,12})》", reference_text):
            if title not in base_terms and title not in dynamic_terms:
                dynamic_terms.append(title)
        for term in re.findall(r"([\u4e00-\u9fff]{2,8})（[\u0f00-\u0fff]", reference_text):
            if term not in base_terms and term not in dynamic_terms:
                dynamic_terms.append(term)

    combined = "、".join(base_terms + dynamic_terms[:10])
    prompt = f"以下為台灣繁體中文藏傳佛法口譯：{combined}。"
    return prompt[:max_chars]
