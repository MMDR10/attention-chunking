#!/usr/bin/env python3
"""
attention_chunking_experiment.py — Attention Saturation vs Chunking Bypass
=========================================================================
Tests Gemini's critique: can Chaining/Sliding Window generation bypass
Attention Saturation detection?

Three groups:
  A: Single-pass long generation (~1800 chars) → attention saturates
  B: Chunked generation (5 × ~360 chars, fresh context each) → attention resets
  C: Human long texts (literary corpus) → natural multi-scale modulation

Hypothesis (MKP):
  - Group A: H trajectory shows characteristic decay (attention saturation fingerprint)
  - Group B: Per-chunk H looks "normal" (short-text like), BUT:
      * Splice points show H discontinuity
      * acorr_mean stays negative (L3 signal)
      * Multi-scale acorr differs from human
  - Both A and B differ from C on L3 (acorr_mean sign)

Output:
  - Per-sentence H trajectory for each text
  - Splice-point H jump detection (Group B)
  - acorr comparison across groups
  - Attention saturation curve (Group A)
"""

import numpy as np
import json, re, os, sys, time

# ═══════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════

DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "sk-ws-H.EMXEYYP.FxSy.MEUCIEAjeoazh-Hh-3B_JQ7eEDd2Uajw_Pa63-NkyJ_QqYrpAiEAob_5Nu92wCb58S2Q7TEW2umoYXwVfeSI5Drr35dhyAk")
DASHSCOPE_CHAT_URL = "https://ws-q8016pa2ms7yqc1u.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions"
MODEL = "qwen3.7-plus"  # workspace MaaS endpoint

TOPICS = [
    "coffee",   # 咖啡店隨筆
    "travel",   # 旅行敘事
    "tech",     # 科技評論
]

CHUNK_COUNT = 5
CHUNK_CHARS = 360
SINGLE_CHARS = 1800


# ═══════════════════════════════════════════════════════════
# TEXT GENERATION
# ═══════════════════════════════════════════════════════════

import requests

def call_qwen(prompt, max_tokens=600, temperature=0.8):
    """Call DashScope Qwen API."""
    resp = requests.post(
        DASHSCOPE_CHAT_URL,
        headers={
            "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=120,
    )
    if resp.status_code != 200:
        print(f"  ❌ API error {resp.status_code}: {resp.text[:200]}")
        return None
    data = resp.json()
    return data["choices"][0]["message"]["content"]


PROMPTS = {
    "coffee": {
        "topic_cn": "在咖啡店的午后時光",
        "single": "請寫一篇關於在咖啡店度過午後時光的散文，描寫環境、人物、氣味、聲音、以及內心的感受。要有細節和情感，約1800字。用繁體中文寫。",
        "chunk_intro": "請寫一篇關於咖啡店午後時光的散文，描寫一個人在咖啡店的場景。只寫開頭部分，約350字，繁體中文。",
        "chunk_mid": lambda i: f"繼續咖啡店散文。這是第{i+2}段。請從全新角度切入（不要接續前文），獨立地描寫咖啡店的另一個時刻或另一個細節。約350字，繁體中文。",
    },
    "travel": {
        "topic_cn": "旅行中的風景與感悟",
        "single": "請寫一篇關於旅行的散文，描述在某個地方旅行時的所見所聞、風景、遇到的人，以及旅途中的感悟。要有具體場景和情感。約1800字，用繁體中文寫。",
        "chunk_intro": "請寫一篇旅行散文的開頭，描述抵達一個陌生城市的場景和第一印象。約350字，繁體中文。",
        "chunk_mid": lambda i: f"繼續旅行散文。這是第{i+2}段。請從全新角度切入，獨立地描寫旅途中的另一個場景或經歷。約350字，繁體中文。",
    },
    "tech": {
        "topic_cn": "人工智慧的發展與反思",
        "single": "請寫一篇關於人工智慧發展的評論文章，討論AI技術的進步、社會影響、倫理問題。要有分析有觀點，不要只列舉事實。約1800字，用繁體中文寫。",
        "chunk_intro": "請寫一篇AI發展評論的開頭，討論當前AI技術的一個面向。約350字，繁體中文。",
        "chunk_mid": lambda i: f"繼續AI評論。這是第{i+2}段。請從全新角度切入，獨立討論AI的另一個面向。約350字，繁體中文。",
    },
}


# ═══════════════════════════════════════════════════════════
# Ô-HAT ENGINE (reused from existing pipeline)
# ═══════════════════════════════════════════════════════════

def compute_helicity(trajectory, max_H=100):
    if len(trajectory) < 6:
        return np.nan
    traj = np.array(trajectory) - np.mean(trajectory, axis=0)
    try:
        U, S, Vt = np.linalg.svd(traj, full_matrices=False)
        pc_traj = U[:, :min(3, len(S))] @ np.diag(S[:min(3, len(S))])
    except np.linalg.LinAlgError:
        return np.nan
    if len(pc_traj) < 4:
        return np.nan
    tangents = np.diff(pc_traj, axis=0)
    helicities = []
    for i in range(len(tangents) - 1):
        v1, v2 = tangents[i], tangents[i + 1]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-10 or n2 < 1e-10:
            continue
        v1u = v1 / n1
        v2_par = np.dot(v2, v1u) * v1u
        v2_perp = v2 - v2_par
        helicities.append(
            min(np.linalg.norm(v2_perp) / (np.linalg.norm(v2_par) + 1e-10), max_H)
        )
    return np.mean(helicities) if helicities else np.nan


def sentence_split(text):
    delimiters = r"[。！？\n\.\!\?;；]+"
    raw = re.split(delimiters, text)
    sents = [s.strip() for s in raw if len(s.strip()) > 3]
    # If too few sentences, try comma-splitting
    if len(sents) < 5:
        soft = []
        for s in raw:
            s = s.strip()
            if len(s) <= 3:
                continue
            clauses = re.split(r"[，,、]+", s)
            for c in clauses:
                c = c.strip()
                if len(c) > 3:
                    soft.append(c)
        if len(soft) > len(sents):
            sents = soft
    return sents


ZH_FUNCTION = set("""
的 了 是 在 和 也 不 都 就 要 會 有 我 你 他 她 它 們
這 那 哪 什麼 怎麼 為 對 把 被 讓 給 跟 從 向 到
與 及 或 但 而 卻 且 並 就 才 只 又 再 還 也
已經 正在 將 可以 能夠 應該 必須 需要 可能 可以
因為 所以 如果 雖然 但是 然而 而且 並且 或者
的 地 得 著 了 過
之 以 所 者 其 於 乎
很 太 更 最 非 極 比較 非常
一個 個 些 種 次 遍 趟 回
""".split())


# ═══════════════════════════════════════════════════════════
# ANALYSIS FUNCTIONS
# ═══════════════════════════════════════════════════════════

def per_sentence_features(text):
    """Extract per-sentence function/content densities for trajectory analysis."""
    sents = sentence_split(text)
    if len(sents) < 3:
        return None

    func_density = []
    content_density = []
    func_feat = []
    content_feat = []
    sent_lens = []

    for sent in sents:
        chars = list(sent)
        n_total = max(len(chars), 1)
        n_func = sum(1 for c in chars if c in ZH_FUNCTION)
        n_content = sum(1 for c in chars if c not in ZH_FUNCTION and c.strip())

        fd = n_func / n_total
        cd = n_content / n_total

        func_density.append(fd)
        content_density.append(cd)
        func_feat.append([n_func, fd, 0, 0])
        content_feat.append([n_content, cd, 0, 0])
        sent_lens.append(n_total)

    # Overall H
    H_func = compute_helicity(np.array(func_feat))
    H_content = compute_helicity(np.array(content_feat))
    delta_H = H_func - H_content if not (np.isnan(H_func) or np.isnan(H_content)) else np.nan

    # Autocorrelation
    cd_arr = np.array(content_density)
    fd_arr = np.array(func_density)
    if len(cd_arr) > 2:
        cdm = np.mean(cd_arr)
        num_c = np.sum((cd_arr[1:] - cdm) * (cd_arr[:-1] - cdm))
        den_c = np.sum((cd_arr - cdm) ** 2)
        acorr_content = float(num_c / den_c) if den_c > 1e-10 else 0.0
    else:
        acorr_content = 0.0

    if len(fd_arr) > 2:
        fdm = np.mean(fd_arr)
        num_f = np.sum((fd_arr[1:] - fdm) * (fd_arr[:-1] - fdm))
        den_f = np.sum((fd_arr - fdm) ** 2)
        acorr_func = float(num_f / den_f) if den_f > 1e-10 else 0.0
    else:
        acorr_func = 0.0

    acorr_mean = (acorr_content + acorr_func) / 2

    # Variance metrics
    var_content = float(np.var(cd_arr))
    var_func = float(np.var(fd_arr))
    cv_sent_len = float(np.std(sent_lens) / max(np.mean(sent_lens), 1))

    return {
        "N_sents": len(sents),
        "N_chars": sum(sent_lens),
        "H_core": round(H_func, 3) if not np.isnan(H_func) else None,
        "H_shell": round(H_content, 3) if not np.isnan(H_content) else None,
        "delta_H": round(delta_H, 3) if not np.isnan(delta_H) else None,
        "acorr_content": round(acorr_content, 4),
        "acorr_func": round(acorr_func, 4),
        "acorr_mean": round(acorr_mean, 4),
        "Var_content_density": round(var_content, 5),
        "CV_sent_len": round(cv_sent_len, 3),
        "content_density_traj": [round(x, 4) for x in cd_arr],
        "func_density_traj": [round(x, 4) for x in fd_arr],
        "sent_lens": sent_lens,
    }


def compute_sliding_H(text, window_sents=5, step=2):
    """Compute H in sliding windows to detect attention saturation curve."""
    sents = sentence_split(text)
    if len(sents) < window_sents:
        return None

    windows = []
    for i in range(0, len(sents) - window_sents + 1, step):
        window_text = "。".join(sents[i:i+window_sents])
        feat = per_sentence_features(window_text)
        if feat and feat["H_core"] is not None and feat["H_shell"] is not None:
            windows.append({
                "start_sent": i,
                "end_sent": i + window_sents,
                "H_core": feat["H_core"],
                "H_shell": feat["H_shell"],
                "delta_H": feat["delta_H"],
            })
    return windows


def detect_splice_discontinuity(chunk_results):
    """Detect H jumps at splice points between independently generated chunks.

    For each chunk, we have its full per-sentence features.
    We check if the transition from chunk N's last sentence to chunk N+1's
    first sentence shows anomalous H jump compared to within-chunk transitions.
    """
    discontinuities = []
    for i in range(len(chunk_results) - 1):
        curr = chunk_results[i]
        next_c = chunk_results[i + 1]

        # Last sentence of current chunk vs first sentence of next chunk
        # We use content_density as the primary signal
        if "content_density_traj" in curr and "content_density_traj" in next_c:
            curr_last = curr["content_density_traj"][-1]
            next_first = next_c["content_density_traj"][0]
            jump = abs(next_first - curr_last)

            # Within-chunk average step size for comparison
            within_steps = []
            traj = curr["content_density_traj"]
            for j in range(len(traj) - 1):
                within_steps.append(abs(traj[j+1] - traj[j]))

            within_mean = np.mean(within_steps) if within_steps else 0.001
            within_std = np.std(within_steps) if len(within_steps) > 1 else within_mean * 0.5

            z_score = (jump - within_mean) / max(within_std, 1e-6)

            discontinuities.append({
                "splice_index": i,
                "jump": round(jump, 5),
                "within_mean": round(within_mean, 5),
                "z_score": round(z_score, 2),
                "is_anomalous": bool(z_score > 2.0),
            })

    return discontinuities


# ═══════════════════════════════════════════════════════════
# HUMAN LONG TEXTS (literary corpus)
# ═══════════════════════════════════════════════════════════

HUMAN_LONG_TEXTS = {
    "HUMAN_背影_朱自清": {
        "text": """我與父親不相見已有二年餘了，我最不能忘記的是他的背影。那年冬天，祖母死了，父親的差使也交卸了，正是禍不單行的日子。我從北京到徐州，打算跟著父親奔喪回家。到徐州見著父親，看見滿院狼籍的東西，又想起祖母，不禁簌簌地流下眼淚。父親說：「事已如此，不必難過，好在天無絕人之路！」回家變賣典質，父親還了虧空。又借錢辦了喪事。這些日子，家中光景很是慘澹，一半為了喪事，一半為了父親賦閒。喪事完畢，父親要到南京謀事，我也要回到北京唸書，我們便同行。到南京時，有朋友約去遊逛，勾留了一日。第二日上午便須渡江到浦口，下午上車北去。父親因為事忙，本已說定不送我，叫旅館裡一個熟識的茶房陪我同去。他再三囑咐茶房，甚是仔細。但他終於不放心，怕茶房不妥貼，頗躊躇了一會。其實我那年已二十歲，北京已來往過兩三次，是沒有什麼要緊的了。他躊躇了一會，終於決定還是自己送我去。我兩三回勸他不必去，他只說：「不要緊，他們去不好！」我們過了江，進了車站。我買票，他忙著照看行李。行李太多了，得向腳夫行些小費才可過去。他便又忙著和他們講價錢。我那時真是聰明過分，總覺他說話不大漂亮，非自己插嘴不可。但他終於講定了價錢，就送我上車。他給我揀定了靠車門的一張椅子，我將他給我做的紫毛大衣鋪好座位。他囑我路上小心，夜裡要警醒些，不要受涼，又囑托茶房好好照應我。我心裡暗笑他的迂。他們只認得錢，托他們直是白托。而且我這樣大年紀的人，難道還不能料理自己麼？唉，我現在想想，那時真是太聰明了。我說道：「爸爸，你走吧。」他望車外看了看，說：「我買幾個橘子去。你就在此地，不要走動。」我看那邊月台的柵欄外有幾個賣東西的等著顧客。走到那邊月台，須穿過鐵道，須跳下去又爬上去。父親是一個胖子，走過去自然要費事些。我本來要去的，他不肯，只好讓他去。我看見他戴著黑布小帽，穿著黑布大馬褂，深青布棉袍，蹣跚地走到鐵道邊，慢慢探身下去，尚不大難。可是他穿過鐵道，要爬上那邊月台，就不容易了。他用兩手攀著上面，兩腳再向上縮。他肥胖的身子向左微傾，顯出努力的樣子。這時我看見他的背影，我的淚很快地流下來了。我趕緊拭乾了淚，怕他看見，也怕別人看見。我再向外看時，他已抱了朱紅的橘子往回走了。過鐵道時，他先將橘子散放在地上，自己慢慢爬下，再抱起橘子走。到這邊時，我趕緊去攙他。他和我走到車上，將橘子一股腦兒放在我的皮大衣上。於是撲撲衣上的泥土，心裡很輕鬆似的。過一會說：「我走了，到那邊來信！」我望著他走出去。他走了幾步，回過頭看見我，說：「進去吧，裡邊沒人。」等他的背影混入來來往往的人裡，再找不著了，我便進來坐下，我的眼淚又來了。""",
    },
    "HUMAN_荷塘月色_朱自清": {
        "text": """這幾天心裡頗不寧靜。今晚在院子裡坐著乘涼，忽然想起日日走過的荷塘，在這滿月的光裡，總該另有一番樣子吧。月亮漸漸地升高了，牆外馬路上孩子們的歡笑，已經聽不見了。妻在屋裡拍著閏兒，迷迷糊糊地哼著眠歌。我悄悄地披了大衫，帶上門出去。沿著荷塘，是一條曲折的小煤屑路。這是一條幽僻的路，白天也少人走，夜晚更加寂寞。荷塘四面，長著許多樹，蓊蓊鬱鬱的。路的一旁，是些楊柳，和一些不知道名字的樹。沒有月光的晚上，這路上陰森森的，有些怕人。今晚卻很好，雖然月光也還是淡淡的。路上只我一個人，背著手踱著。這一片天地好像是我的。我也像超出了平常的自己，到了另一世界裡。我愛熱鬧，也愛冷靜。愛群居，也愛獨處。像今晚上，一個人在這蒼茫的月下，什麼都可以想，什麼都可以不想，便覺是個自由的人。白天裡一定要做的事，一定要說的話，現在都可不理。這是獨處的妙處，我且受用這無邊的荷香月色好了。曲曲折折的荷塘上面，彌望的是田田的葉子。葉子出水很高，像亭亭的舞女的裙。層層的葉子中間，零星地點綴著些白花，有嬝娜地開著的，有羞澀地打著朵兒的。正如一粒粒的明珠，又如碧天裡的星星，又如剛出浴的美人。微風過處，送來縷縷清香，彷彿遠處高樓上渺茫的歌聲似的。這時候葉子與花也有一絲的顫動，像閃電般，霎時傳過荷塘的那邊去了。葉子本是肩並肩密密地挨著，這便宛然有了一道凝碧的波痕。葉子底下是脈脈的流水，遮住了，不能見一些顏色。而葉子卻更見風致了。月光如流水一般，靜靜地瀉在這一片葉子和花上。薄薄的青霧浮起在荷塘裡。葉子和花彷彿在牛乳中洗過一樣，又像籠著輕紗的夢。雖然是滿月，天上卻有一層淡淡的雲，所以不能朗照。但我以為這恰是到了好處——酣眠固不可少，小睡也別有風味的。月光是隔了樹照過來的，高處叢生的灌木，落下參差的斑駁的黑影，峭楞楞如鬼一般。彎彎的楊柳的稀疏的倩影，卻又像是畫在荷葉上。塘中的月色並不均勻，但光與影有著和諧的旋律，如梵婀玲上奏著的名曲。荷塘的四面，遠遠近近，高高低低都是樹，而楊柳最多。這些樹將一片荷塘重重圍住。只在小路一旁，漏著幾段空隙，像是特為月光留下的。樹色一例是陰陰的，乍看像一團煙霧。但楊柳的豐姿，便在煙霧裡也辨得出。樹梢上隱隱約約的是一帶遠山，只有些大意罷了。""",
    },
    "HUMAN_從百草園到三味書屋_魯迅": {
        "text": """我家的後面有一個很大的園，相傳叫作百草園。現在是早已並屋子一起賣給朱文公的子孫了，連那最末次的相見也已經隔了七八年，其中似乎確鑿只有一些野草；但那時卻是我的樂園。不必說碧綠的菜畦，光滑的石井欄，高大的皂莢樹，紫紅的桑椹；也不必說鳴蟬在樹葉裡長吟，肥胖的黃蜂伏在菜花上，輕捷的叫天子忽然從草間直竄向雲霄裡去了。單是周圍的短短的泥牆根一帶，就有無限趣味。油蛉在這裡低唱，蟋蟀們在這裡彈琴。翻開斷磚來，有時會遇見蜈蚣。還有斑蝥，倘若用手指按住它的脊梁，便會拍的一聲，從後竅噴出一陣煙霧。何首烏藤和木蓮藤纏絡著，木蓮有蓮房一般的果實，何首烏有臃腫的根。有人說，何首烏根是有像人形的，吃了便可以成仙，我於是常常拔它起來，牽連不斷地拔起來，也曾因此弄壞了泥牆，卻從來沒有見過有一塊根像人樣。如果不怕刺，還可以摘到覆盆子，像小珊瑚珠攢成的小球，又酸又甜，色味都比桑椹要好得遠。長的草裡是不去的，因為相傳這園裡有一條很大的赤練蛇。長媽媽曾經講給我一個故事聽。先前，有一個讀書人住在古廟裡用功，晚間，在院子裡納涼的時候，突然聽到有人在叫他。答應著，四面看時，卻見一個美女的臉露在牆頭上，向他一笑，隱去了。他很高興，但竟給那走來夜談的老和尚識破了機關。說他臉上有些妖氣，一定遇見美女蛇了。這是人首蛇身的怪物，能喚人名，倘一答應，夜間便要來吃這人的肉的。他自然嚇得要死，而那老和尚卻道無妨，給他一個小盒子，說只要放在枕邊，便可高枕而臥。他雖然照樣辦，卻總是睡不著，當然睡不著的。到半夜，果然來了，沙沙沙！門外像是風雨聲。他正抖作一團時，卻聽得豁的一聲，一道金光從枕邊飛出，外面便什麼聲音也沒有了，那金光也就飛回來，斂在盒子裡。後來呢？後來，老和尚說，這是飛蜈蚣，它能吸蛇的腦髓，美女蛇就被它治死了。結末的教訓是：所以倘有陌生的聲音叫你的名字，你萬不可答應他。""",
    },
}


# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "..", "data", "linguistic")
    os.makedirs(data_dir, exist_ok=True)

    all_results = {}

    # ═══════════════════════════════════════════════════════
    # STEP 1: Generate AI texts
    # ═══════════════════════════════════════════════════════

    print("=" * 90)
    print("STEP 1: GENERATING AI TEXTS")
    print("=" * 90)

    ai_texts = {}  # key -> full text

    for topic in TOPICS:
        topic_info = PROMPTS[topic]
        
        # --- Group A: Single-pass long generation ---
        print(f"\n  [{topic}] Group A — Single-pass ({SINGLE_CHARS} chars)...")
        key_a = f"AI_{topic}_single"
        text_a = call_qwen(topic_info["single"], max_tokens=1200, temperature=0.8)
        if text_a:
            ai_texts[key_a] = {
                "text": text_a,
                "group": "A_single",
                "topic": topic,
                "n_chars": len(text_a),
            }
            print(f"    ✅ {len(text_a)} chars")
        else:
            print(f"    ❌ Failed")
        
        # --- Group B: Chunked generation ---
        print(f"  [{topic}] Group B — Chunked (5 × ~{CHUNK_CHARS} chars)...")
        chunks = []
        for i in range(CHUNK_COUNT):
            if i == 0:
                prompt = topic_info["chunk_intro"]
            else:
                prompt = topic_info["chunk_mid"](i)
            chunk_text = call_qwen(prompt, max_tokens=400, temperature=0.8)
            if chunk_text:
                chunks.append(chunk_text)
                print(f"    chunk {i+1}: {len(chunk_text)} chars")
            else:
                print(f"    chunk {i+1}: ❌ Failed")
            time.sleep(0.5)  # rate limit

        if len(chunks) == CHUNK_COUNT:
            full_text_b = "\n\n".join(chunks)
            key_b = f"AI_{topic}_chunked"
            ai_texts[key_b] = {
                "text": full_text_b,
                "group": "B_chunked",
                "topic": topic,
                "n_chars": len(full_text_b),
                "chunks": chunks,
                "n_chunks": len(chunks),
            }
            print(f"    ✅ Total: {len(full_text_b)} chars ({len(chunks)} chunks)")
        else:
            print(f"    ❌ Only {len(chunks)}/{CHUNK_COUNT} chunks generated")

    # Save generated texts
    gen_path = os.path.join(data_dir, "attention_chunking_generated.json")
    with open(gen_path, "w") as f:
        json.dump(ai_texts, f, ensure_ascii=False, indent=2)
    print(f"\n  Generated texts saved → {gen_path}")

    # ═══════════════════════════════════════════════════════
    # STEP 2: Analyze all texts
    # ═══════════════════════════════════════════════════════

    print("\n" + "=" * 90)
    print("STEP 2: Ô-HAT ANALYSIS")
    print("=" * 90)

    analysis = {}  # key -> full analysis dict

    # --- AI texts ---
    for key, info in ai_texts.items():
        text = info["text"]
        print(f"\n  [{key}] group={info['group']}, {info['n_chars']} chars")

        # Full per-sentence analysis
        feat = per_sentence_features(text)
        if feat:
            feat["key"] = key
            feat["group"] = info["group"]
            feat["topic"] = info["topic"]
            analysis[key] = feat
            print(f"    N_sents={feat['N_sents']}, H_core={feat['H_core']}, "
                  f"H_shell={feat['H_shell']}, ΔH={feat['delta_H']}, "
                  f"acorr_mean={feat['acorr_mean']}")

        # Sliding window H (attention saturation curve)
        if info["group"] == "A_single":
            sw = compute_sliding_H(text, window_sents=6, step=3)
            if sw:
                analysis[key]["sliding_H"] = sw
                H_traj = [w["delta_H"] for w in sw if w["delta_H"] is not None]
                if H_traj:
                    # Linear regression on trajectory index
                    x = np.arange(len(H_traj))
                    slope = np.polyfit(x, H_traj, 1)[0]
                    analysis[key]["H_trend_slope"] = round(float(slope), 4)
                    print(f"    Sliding H windows: {len(sw)}, trend slope: {slope:+.4f}")
                else:
                    analysis[key]["H_trend_slope"] = None

        # Chunk-level analysis (for Group B)
        if info["group"] == "B_chunked" and "chunks" in info:
            chunk_analyses = []
            for i, chunk in enumerate(info["chunks"]):
                cf = per_sentence_features(chunk)
                if cf:
                    cf["chunk_idx"] = i
                    chunk_analyses.append(cf)
            analysis[key]["chunk_analyses"] = chunk_analyses

            # Splice point discontinuity
            disc = detect_splice_discontinuity(chunk_analyses)
            analysis[key]["splice_discontinuities"] = disc
            n_anomalous = sum(1 for d in disc if d["is_anomalous"])
            print(f"    Chunks: {len(chunk_analyses)}, splice discontinuities: "
                  f"{n_anomalous}/{len(disc)} anomalous")

    # --- Human long texts ---
    for key, info in HUMAN_LONG_TEXTS.items():
        text = info["text"]
        print(f"\n  [{key}] HUMAN, {len(text)} chars")

        feat = per_sentence_features(text)
        if feat:
            feat["key"] = key
            feat["group"] = "C_human"
            feat["topic"] = "literary"
            analysis[key] = feat
            print(f"    N_sents={feat['N_sents']}, H_core={feat['H_core']}, "
                  f"H_shell={feat['H_shell']}, ΔH={feat['delta_H']}, "
                  f"acorr_mean={feat['acorr_mean']}")

        # Sliding window H for human too
        sw = compute_sliding_H(text, window_sents=6, step=3)
        if sw:
            analysis[key]["sliding_H"] = sw
            H_traj = [w["delta_H"] for w in sw if w["delta_H"] is not None]
            if H_traj:
                x = np.arange(len(H_traj))
                slope = np.polyfit(x, H_traj, 1)[0]
                analysis[key]["H_trend_slope"] = round(float(slope), 4)
                print(f"    Sliding H windows: {len(sw)}, trend slope: {slope:+.4f}")

    # ═══════════════════════════════════════════════════════
    # STEP 3: GROUP COMPARISON
    # ═══════════════════════════════════════════════════════

    print("\n" + "=" * 90)
    print("STEP 3: GROUP COMPARISON")
    print("=" * 90)

    groups = {"A_single": [], "B_chunked": [], "C_human": []}
    for key, a in analysis.items():
        g = a.get("group", "?")
        if g in groups:
            groups[g].append(a)

    for gname, items in groups.items():
        if not items:
            continue
        print(f"\n  ┌─ {gname} (n={len(items)}) ─┐")

        metrics = {
            "H_core": [],
            "H_shell": [],
            "delta_H": [],
            "acorr_mean": [],
            "Var_content_density": [],
            "CV_sent_len": [],
        }

        for a in items:
            for m in metrics:
                val = a.get(m)
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    metrics[m].append(val)

        for m, vals in metrics.items():
            if vals:
                print(f"  │ {m:<22} {np.mean(vals):>+8.3f} ± {np.std(vals):.3f}  "
                      f"[{min(vals):+.3f}, {max(vals):+.3f}]")

        # Attention saturation trend
        slopes = [a.get("H_trend_slope") for a in items if a.get("H_trend_slope") is not None]
        if slopes:
            print(f"  │ {'H_trend_slope':<22} {np.mean(slopes):>+8.4f} ± {np.std(slopes):.4f}")

        # Splice discontinuities (B only)
        if gname == "B_chunked":
            all_disc = []
            for a in items:
                for d in a.get("splice_discontinuities", []):
                    all_disc.append(d)
            if all_disc:
                z_scores = [d["z_score"] for d in all_disc]
                n_anom = sum(1 for d in all_disc if d["is_anomalous"])
                print(f"  │ {'splice_z_mean':<22} {np.mean(z_scores):>+8.2f} ± {np.std(z_scores):.2f}")
                print(f"  │ {'splice_anomalous':<22} {n_anom}/{len(all_disc)} ({100*n_anom/len(all_disc):.0f}%)")

        print(f"  └{'─'*30}┘")

    # ═══════════════════════════════════════════════════════
    # STEP 4: KEY SIGNAL DETECTION
    # ═══════════════════════════════════════════════════════

    print("\n" + "=" * 90)
    print("STEP 4: KEY DETECTION SIGNALS")
    print("=" * 90)

    # Signal 1: acorr_mean sign (human > 0, AI < 0)
    print("\n  ── Signal 1: acorr_mean sign ──")
    for gname in ["C_human", "A_single", "B_chunked"]:
        items = groups.get(gname, [])
        if not items:
            continue
        acorrs = []
        for a in items:
            v = a.get("acorr_mean")
            if v is not None and not np.isnan(v):
                acorrs.append(v)
        if acorrs:
            pos_rate = sum(1 for x in acorrs if x > 0) / len(acorrs) * 100
            print(f"  {gname:<15} acorr_mean={np.mean(acorrs):+.4f}  "
                  f">0 rate={pos_rate:.0f}%  values={[f'{x:+.3f}' for x in acorrs]}")

    # Signal 2: Attention saturation (A_single only)
    print("\n  ── Signal 2: Attention Saturation (H trend slope) ──")
    for gname in ["C_human", "A_single", "B_chunked"]:
        items = groups.get(gname, [])
        slopes = [a.get("H_trend_slope") for a in items if a.get("H_trend_slope") is not None]
        if slopes:
            print(f"  {gname:<15} H_trend_slope={np.mean(slopes):+.4f} "
                  f"(neg = saturation, pos = anti-saturation)")

    # Signal 3: Splice discontinuity (B_chunked only)
    print("\n  ── Signal 3: Splice Discontinuity (B_chunked only) ──")
    for a in groups.get("B_chunked", []):
        disc = a.get("splice_discontinuities", [])
        if disc:
            jumps = [d["z_score"] for d in disc]
            print(f"  {a['key']:<30} z_scores={[f'{z:+.1f}' for z in jumps]}  "
                  f"anomalous={sum(1 for d in disc if d['is_anomalous'])}/{len(disc)}")

    # ═══════════════════════════════════════════════════════
    # STEP 5: SAVE
    # ═══════════════════════════════════════════════════════

    # Clean up non-serializable values
    for key in analysis:
        for k in list(analysis[key].keys()):
            v = analysis[key][k]
            if isinstance(v, (np.floating,)):
                analysis[key][k] = float(v) if not np.isnan(v) else None
            elif isinstance(v, np.ndarray):
                analysis[key][k] = v.tolist()

    result_path = os.path.join(data_dir, "attention_chunking_results.json")
    output = {
        "experiment": "Attention Saturation vs Chunking Bypass",
        "date": "2026-07-24",
        "hypothesis": "Attention固化在單次長文中暴露AI，分段拼接在splice point暴露",
        "model": MODEL,
        "groups": {
            "A_single": "Single-pass ~1800 chars",
            "B_chunked": "5 chunks × ~360 chars, fresh context each",
            "C_human": "Literary corpus (朱自清, 魯迅)",
        },
        "n_texts": len(analysis),
        "analysis": analysis,
        "generated_texts": ai_texts,
    }

    with open(result_path, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved → {result_path}")

    # ═══════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════

    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)

    # Detection table
    print(f"\n  {'Text':<30} {'Group':<12} {'ΔH':>8} {'acorr':>8} {'Trend':>8} {'Verdict':>12}")
    print(f"  {'─'*30} {'─'*12} {'─'*8} {'─'*8} {'─'*8} {'─'*12}")
    for key, a in sorted(analysis.items()):
        g = a.get("group", "?")
        dh = a.get("delta_H")
        ac = a.get("acorr_mean")
        tr = a.get("H_trend_slope")

        # Verdict logic
        signals = []
        if ac is not None and ac < 0:
            signals.append("acorr<0")
        if tr is not None and tr < -0.01:
            signals.append("attention_decay")
        disc = a.get("splice_discontinuities", [])
        if disc and any(d["is_anomalous"] for d in disc):
            signals.append("splice_jump")

        verdict = "AI" if signals else ("HUMAN" if g == "C_human" else "UNCLEAR")

        dh_s = f"{dh:+.2f}" if dh is not None else "N/A"
        ac_s = f"{ac:+.3f}" if ac is not None else "N/A"
        tr_s = f"{tr:+.3f}" if tr is not None else "N/A"

        print(f"  {key:<30} {g:<12} {dh_s:>8} {ac_s:>8} {tr_s:>8} {verdict:>12}")


if __name__ == "__main__":
    main()
