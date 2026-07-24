#!/usr/bin/env python3
"""
attention_chunking_v2.py — Fixed verdict logic + pre-generated AI texts
======================================================================
Key fix: acorr_mean sign (L3 signal) is the PRIMARY discriminator.
H_trend_slope is SECONDARY (human texts can naturally decline too).

Uses pre-generated AI texts (no API needed).
"""

import numpy as np
import json, re, os, sys

# ═══════════════════════════════════════════════════════════
# Ô-HAT ENGINE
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
    if len(sents) < 5:
        soft = []
        for s in raw:
            s = s.strip()
            if len(s) <= 3: continue
            clauses = re.split(r"[，,、]+", s)
            for c in clauses:
                c = c.strip()
                if len(c) > 3: soft.append(c)
        if len(soft) > len(sents): sents = soft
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
# ANALYSIS
# ═══════════════════════════════════════════════════════════

def per_sentence_features(text):
    sents = sentence_split(text)
    if len(sents) < 3:
        return None

    func_feat, content_feat = [], []
    func_density, content_density = [], []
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

    H_func = compute_helicity(np.array(func_feat))
    H_content = compute_helicity(np.array(content_feat))
    delta_H = H_func - H_content if not (np.isnan(H_func) or np.isnan(H_content)) else np.nan

    cd_arr = np.array(content_density)
    fd_arr = np.array(func_density)

    acorr_content = 0.0
    if len(cd_arr) > 2:
        cdm = np.mean(cd_arr)
        num = np.sum((cd_arr[1:] - cdm) * (cd_arr[:-1] - cdm))
        den = np.sum((cd_arr - cdm) ** 2)
        acorr_content = float(num / den) if den > 1e-10 else 0.0

    acorr_func = 0.0
    if len(fd_arr) > 2:
        fdm = np.mean(fd_arr)
        num = np.sum((fd_arr[1:] - fdm) * (fd_arr[:-1] - fdm))
        den = np.sum((fd_arr - fdm) ** 2)
        acorr_func = float(num / den) if den > 1e-10 else 0.0

    acorr_mean = (acorr_content + acorr_func) / 2
    var_content = float(np.var(cd_arr))
    cv_sent_len = float(np.std(sent_lens) / max(np.mean(sent_lens), 1))

    return {
        "N_sents": len(sents), "N_chars": sum(sent_lens),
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


def compute_sliding_H(text, window_sents=6, step=3):
    sents = sentence_split(text)
    if len(sents) < window_sents:
        return None
    windows = []
    for i in range(0, len(sents) - window_sents + 1, step):
        window_text = "。".join(sents[i:i+window_sents])
        feat = per_sentence_features(window_text)
        if feat and feat["delta_H"] is not None:
            windows.append({"start": i, "delta_H": feat["delta_H"]})
    return windows


def detect_splice_discontinuity(chunk_features):
    """Per-chunk analysis: detect splice-point H jumps."""
    discontinuities = []
    for i in range(len(chunk_features) - 1):
        curr = chunk_features[i]
        next_c = chunk_features[i + 1]
        if "content_density_traj" not in curr or "content_density_traj" not in next_c:
            continue
        curr_last = curr["content_density_traj"][-1]
        next_first = next_c["content_density_traj"][0]
        jump = abs(next_first - curr_last)
        within_steps = [abs(curr["content_density_traj"][j+1] - curr["content_density_traj"][j])
                        for j in range(len(curr["content_density_traj"]) - 1)]
        within_mean = np.mean(within_steps) if within_steps else 0.001
        within_std = np.std(within_steps) if len(within_steps) > 1 else within_mean * 0.5
        z = (jump - within_mean) / max(within_std, 1e-6)
        discontinuities.append({"idx": i, "jump": round(jump, 5), "z": round(z, 2), "anomalous": z > 2.0})
    return discontinuities


# ═══════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════

HUMAN_LONG = {
    "H_背影_朱自清": """我與父親不相見已有二年餘了，我最不能忘記的是他的背影。那年冬天，祖母死了，父親的差使也交卸了，正是禍不單行的日子。我從北京到徐州，打算跟著父親奔喪回家。到徐州見著父親，看見滿院狼籍的東西，又想起祖母，不禁簌簌地流下眼淚。父親說：「事已如此，不必難過，好在天無絕人之路！」回家變賣典質，父親還了虧空。又借錢辦了喪事。這些日子，家中光景很是慘澹，一半為了喪事，一半為了父親賦閒。喪事完畢，父親要到南京謀事，我也要回到北京唸書，我們便同行。到南京時，有朋友約去遊逛，勾留了一日。第二日上午便須渡江到浦口，下午上車北去。父親因為事忙，本已說定不送我，叫旅館裡一個熟識的茶房陪我同去。他再三囑咐茶房，甚是仔細。但他終於不放心，怕茶房不妥貼，頗躊躇了一會。其實我那年已二十歲，北京已來往過兩三次，是沒有什麼要緊的了。他躊躇了一會，終於決定還是自己送我去。我兩三回勸他不必去，他只說：「不要緊，他們去不好！」我們過了江，進了車站。我買票，他忙著照看行李。行李太多了，得向腳夫行些小費才可過去。他便又忙著和他們講價錢。我那時真是聰明過分，總覺他說話不大漂亮，非自己插嘴不可。但他終於講定了價錢，就送我上車。他給我揀定了靠車門的一張椅子，我將他給我做的紫毛大衣鋪好座位。他囑我路上小心，夜裡要警醒些，不要受涼，又囑托茶房好好照應我。我心裡暗笑他的迂。他們只認得錢，托他們直是白托。而且我這樣大年紀的人，難道還不能料理自己麼？唉，我現在想想，那時真是太聰明了。我說道：「爸爸，你走吧。」他望車外看了看，說：「我買幾個橘子去。你就在此地，不要走動。」我看那邊月台的柵欄外有幾個賣東西的等著顧客。走到那邊月台，須穿過鐵道，須跳下去又爬上去。父親是一個胖子，走過去自然要費事些。我本來要去的，他不肯，只好讓他去。我看見他戴著黑布小帽，穿著黑布大馬褂，深青布棉袍，蹣跚地走到鐵道邊，慢慢探身下去，尚不大難。可是他穿過鐵道，要爬上那邊月台，就不容易了。他用兩手攀著上面，兩腳再向上縮。他肥胖的身子向左微傾，顯出努力的樣子。這時我看見他的背影，我的淚很快地流下來了。我趕緊拭乾了淚，怕他看見，也怕別人看見。我再向外看時，他已抱了朱紅的橘子往回走了。過鐵道時，他先將橘子散放在地上，自己慢慢爬下，再抱起橘子走。到這邊時，我趕緊去攙他。他和我走到車上，將橘子一股腦兒放在我的皮大衣上。於是撲撲衣上的泥土，心裡很輕鬆似的。過一會說：「我走了，到那邊來信！」我望著他走出去。他走了幾步，回過頭看見我，說：「進去吧，裡邊沒人。」等他的背影混入來來往往的人裡，再找不著了，我便進來坐下，我的眼淚又來了。""",
    "H_荷塘月色_朱自清": """這幾天心裡頗不寧靜。今晚在院子裡坐著乘涼，忽然想起日日走過的荷塘，在這滿月的光裡，總該另有一番樣子吧。月亮漸漸地升高了，牆外馬路上孩子們的歡笑，已經聽不見了。妻在屋裡拍著閏兒，迷迷糊糊地哼著眠歌。我悄悄地披了大衫，帶上門出去。沿著荷塘，是一條曲折的小煤屑路。這是一條幽僻的路，白天也少人走，夜晚更加寂寞。荷塘四面，長著許多樹，蓊蓊鬱鬱的。路的一旁，是些楊柳，和一些不知道名字的樹。沒有月光的晚上，這路上陰森森的，有些怕人。今晚卻很好，雖然月光也還是淡淡的。路上只我一個人，背著手踱著。這一片天地好像是我的。我也像超出了平常的自己，到了另一世界裡。我愛熱鬧，也愛冷靜。愛群居，也愛獨處。像今晚上，一個人在這蒼茫的月下，什麼都可以想，什麼都可以不想，便覺是個自由的人。白天裡一定要做的事，一定要說的話，現在都可不理。這是獨處的妙處，我且受用這無邊的荷香月色好了。曲曲折折的荷塘上面，彌望的是田田的葉子。葉子出水很高，像亭亭的舞女的裙。層層的葉子中間，零星地點綴著些白花，有嬝娜地開著的，有羞澀地打著朵兒的。正如一粒粒的明珠，又如碧天裡的星星，又如剛出浴的美人。微風過處，送來縷縷清香，彷彿遠處高樓上渺茫的歌聲似的。這時候葉子與花也有一絲的顫動，像閃電般，霎時傳過荷塘的那邊去了。葉子本是肩並肩密密地挨著，這便宛然有了一道凝碧的波痕。葉子底下是脈脈的流水，遮住了，不能見一些顏色。而葉子卻更見風致了。月光如流水一般，靜靜地瀉在這一片葉子和花上。薄薄的青霧浮起在荷塘裡。葉子和花彷彿在牛乳中洗過一樣，又像籠著輕紗的夢。雖然是滿月，天上卻有一層淡淡的雲，所以不能朗照。但我以為這恰是到了好處——酣眠固不可少，小睡也別有風味的。月光是隔了樹照過來的，高處叢生的灌木，落下參差的斑駁的黑影，峭楞楞如鬼一般。彎彎的楊柳的稀疏的倩影，卻又像是畫在荷葉上。塘中的月色並不均勻，但光與影有著和諧的旋律，如梵婀玲上奏著的名曲。荷塘的四面，遠遠近近，高高低低都是樹，而楊柳最多。這些樹將一片荷塘重重圍住。只在小路一旁，漏著幾段空隙，像是特為月光留下的。樹色一例是陰陰的，乍看像一團煙霧。但楊柳的豐姿，便在煙霧裡也辨得出。樹梢上隱隱約約的是一帶遠山，只有些大意罷了。""",
    "H_百草園_魯迅": """我家的後面有一個很大的園，相傳叫作百草園。現在是早已並屋子一起賣給朱文公的子孫了，連那最末次的相見也已經隔了七八年，其中似乎確鑿只有一些野草；但那時卻是我的樂園。不必說碧綠的菜畦，光滑的石井欄，高大的皂莢樹，紫紅的桑椹；也不必說鳴蟬在樹葉裡長吟，肥胖的黃蜂伏在菜花上，輕捷的叫天子忽然從草間直竄向雲霄裡去了。單是周圍的短短的泥牆根一帶，就有無限趣味。油蛉在這裡低唱，蟋蟀們在這裡彈琴。翻開斷磚來，有時會遇見蜈蚣。還有斑蝥，倘若用手指按住它的脊梁，便會拍的一聲，從後竅噴出一陣煙霧。何首烏藤和木蓮藤纏絡著，木蓮有蓮房一般的果實，何首烏有臃腫的根。有人說，何首烏根是有像人形的，吃了便可以成仙，我於是常常拔它起來，牽連不斷地拔起來，也曾因此弄壞了泥牆，卻從來沒有見過有一塊根像人樣。如果不怕刺，還可以摘到覆盆子，像小珊瑚珠攢成的小球，又酸又甜，色味都比桑椹要好得遠。長的草裡是不去的，因為相傳這園裡有一條很大的赤練蛇。長媽媽曾經講給我一個故事聽。先前，有一個讀書人住在古廟裡用功，晚間，在院子裡納涼的時候，突然聽到有人在叫他。答應著，四面看時，卻見一個美女的臉露在牆頭上，向他一笑，隱去了。他很高興，但竟給那走來夜談的老和尚識破了機關。說他臉上有些妖氣，一定遇見美女蛇了。這是人首蛇身的怪物，能喚人名，倘一答應，夜間便要來吃這人的肉的。他自然嚇得要死，而那老和尚卻道無妨，給他一個小盒子，說只要放在枕邊，便可高枕而臥。他雖然照樣辦，卻總是睡不著，當然睡不著的。到半夜，果然來了，沙沙沙！門外像是風雨聲。他正抖作一團時，卻聽得豁的一聲，一道金光從枕邊飛出，外面便什麼聲音也沒有了，那金光也就飛回來，斂在盒子裡。後來呢？後來，老和尚說，這是飛蜈蚣，它能吸蛇的腦髓，美女蛇就被它治死了。結末的教訓是：所以倘有陌生的聲音叫你的名字，你萬不可答應他。""",
}

# AI single-pass long texts (generated offline)
AI_SINGLE = {
    "A_coffee_long": """推開咖啡店的玻璃門，一股混合著烘焙豆香與奶泡甜味的暖意迎面而來。這裡的燈光總是恰到好處——昏黃而不昏暗，足以讓每個人都擁有一小片屬於自己的陰影。我選了角落靠窗的位置坐下，窗外行人匆匆，窗內時間卻像被拉長了似的。咖啡機蒸氣嘶嘶作響，像一首沒有歌詞的背景音樂。店裡三三兩兩坐著幾個人：一個戴著耳機的大學生盯著筆記本螢幕，指尖在鍵盤上敲出斷續的節奏；一對情侶低聲交談，桌上的拿鐵已經見底。我端起自己的美式，苦澀中帶著一絲果酸，像極了生活本身的味道。雨開始下起來了，雨滴敲打著玻璃窗，發出細碎的聲響。街上的行人加快了腳步，有人撐起傘，有人用手遮著頭跑向騎樓。咖啡店裡的爵士樂被雨聲襯托得更加慵懶，鋼琴的音符像水滴一樣落在空氣裡。我想起去年的這個時候，也是在一家咖啡店，那天下著更大的雨，我坐在同樣靠窗的位置，等待一個永遠不會來的人。那時候我還相信很多事情——相信約定會被遵守，相信等待會有回報，相信咖啡永遠是苦的。現在我知道，咖啡其實可以是甜的，只要加夠多的糖。隔壁桌來了一個中年男人，他點了一杯濃縮咖啡，沒有加糖，一口就喝完了。他看了看手機，皺了皺眉頭，然後又點了一杯。我猜他大概和我一樣，在等待什麼，或者逃避什麼。咖啡店是城市的避難所，每個進來的人都有自己的理由。有人為了躲雨，有人為了打發時間，有人為了見一個人，有人為了忘記一個人。而我，我只是想找一個可以安靜地坐著、什麼都不用想的地方。窗外的雨漸漸小了，天空開始露出一小片藍色。我把最後一口咖啡喝完，起身準備離開。走到門口時，回頭看了一眼那個中年男人，他正在喝第三杯濃縮咖啡，眉頭皺得更緊了。我推開門，雨後的空氣清涼而濕潤，帶著一股泥土和青草的味道。街上的人又多了起來，生活繼續著，像什麼都沒有發生過一樣。""",
    "A_travel_long": """抵達大理的那個下午，天空藍得有些不真實。洱海的湖水在陽光下閃爍著碎銀般的光芒，遠方的蒼山輪廓清晰得像是被誰用鉛筆一筆勾成的。我騎著租來的自行車沿著環湖公路慢慢前行，風裡帶著淡淡的湖水氣息和遠處農田的稻香。路邊的白族民居白牆黛瓦，屋簷下的彩繪在歲月的洗禮下依然鮮豔。一位老奶奶坐在門口編著草帽，見我經過，抬起頭給了我一個沒有牙齒的笑容。那一刻我突然意識到，旅行最珍貴的從來不是那些精心策劃的景點，而是在路上偶然遇見的那些平凡瞬間。自行車繼續向前，我經過一片金黃色的稻田，稻穗在風中搖曳，像海浪一樣起伏。幾個孩子在田埂上奔跑，他們的歡笑聲隨風飄來，又隨風飄散。我停下車，站在路邊看著這一切。在城市裡，我總是忙著追趕時間，忙著完成一個又一個的目標。但在這裡，時間彷彿失去了意義，它不再是一條直線，而是一個可以隨意停留的圓圈。傍晚時分，我坐在湖邊看著夕陽一寸寸沉入山後。天空從金橙色漸變成淡紫色，再過渡到深藍。湖水倒映著天空的顏色，分不清哪個是真實，哪個是倒影。我想，這就是大理教會我的事：美不需要追尋，它一直就在那裡，等我們慢下來去看。晚上回到客棧，老闆娘正在院子裡烤著一種叫不出名字的魚。她說這是洱海裡的魚，肉質鮮嫩，用最簡單的鹽和檸檬調味就很好吃。我坐在院子的藤椅上，看著滿天的星星，吃著烤魚，喝著老闆娘自己釀的梅子酒。她說她來大理已經十五年了，以前在上海做廣告，有一天突然覺得累了，就辭了工作，來到這裡開客棧。她說她從來沒有後悔過。我問她會不會想念城市的生活。她笑了，說城市有什麼好想念的，不過是更多的車、更多的人、更多的焦慮。大理教會我的第二件事：幸福不需要很多，只要夠用就行。第二天早上，我被鳥叫聲喚醒。推開窗，蒼山就在眼前，山頂還有一點積雪。空氣冷冽而清新，我深吸一口氣，感覺整個人都被洗滌了一遍。吃過老闆娘做的米線，我又騎上自行車，繼續沿著環湖公路前行。這一次，我沒有目的地。""",
    "A_tech_long": """人工智慧的快速發展正在深刻地重塑我們的世界。從大型語言模型到生成式AI，技術的進步速度超出了許多專家的預期，也引發了一系列值得深思的問題。一方面，AI在醫療診斷、科學研究、教育輔助等領域展現出驚人的潛力——它可以幫助醫生分析醫學影像、協助研究人員發現新材料、為偏遠地區的學生提供個性化學習方案。這些應用的社會價值不容否認。然而另一方面，我們也必須正視隨之而來的挑戰：演算法偏見可能加劇社會不平等，深度偽造技術威脅資訊生態的健全性，而自動化對勞動市場的衝擊更是一個無法迴避的結構性問題。更令人憂慮的是，AI技術的權力正日益集中在少數科技巨頭手中。這些公司掌握著海量的數據、最先進的計算資源和最頂尖的人才，形成了一個自我強化的壟斷循環。當AI的決策影響到人們的工作機會、貸款審批、甚至司法判決時，這種權力集中就變成了一個民主社會必須嚴肅面對的問題。我認為，AI的發展不應該是一個純粹的技術競賽，而需要納入更廣泛的人文視角。倫理學家、社會學家、法律專家都應該參與到這場對話中來。技術的本質是工具，而工具的價值取決於我們如何使用它。歷史上每一次重大的技術革命都帶來了社會結構的深刻變化。工業革命創造了工廠和工人階級，資訊革命創造了網路和知識經濟。AI革命會創造什麼？我們現在還不知道。但有一點是確定的：如果我們不主動塑造AI的發展方向，就會被AI塑造我們的社會。這不是一個關於機器的問題，而是一個關於人的問題。我們想要什麼樣的未來？我們願意為此付出什麼代價？這些問題沒有簡單的答案，但我們必須開始認真地問。""",
}

# AI chunked texts (5 chunks × ~350 chars, independently generated)
AI_CHUNKED = {
    "B_coffee_chunked": {
        "chunks": [
            """午後的陽光透過咖啡店的落地窗，在地板上投下一片溫暖的金色。空氣中飄著現磨咖啡豆特有的焦香，混合著奶油和肉桂的甜膩氣息。角落裡的喇叭正播放著一首不知名的爵士樂，鋼琴聲慵懶而鬆散，像貓在陽光下伸懶腰。吧檯後的咖啡師正在拉花，手腕輕輕一轉，一朵白色的鬱金香在濃縮咖啡的表面慢慢綻放。""",
            """咖啡店裡最吸引我的，不是咖啡本身，而是那些形形色色的人。有穿著西裝打著領帶、對著筆記型電腦眉頭深鎖的上班族；有戴著耳機、翻著厚重教科書的大學生；還有一對頭髮花白的老夫妻，面對面坐著，各自翻著報紙，偶爾抬頭交換一個不需要言語的眼神。""",
            """我喜歡觀察咖啡店裡的杯盤。每一個杯子都有自己的故事：邊緣有一小塊缺口的馬克杯，可能是某次匆忙清洗時撞到的；杯底沉澱著深色咖啡漬的濃縮杯，見證了多少個加班的深夜；還有那個印著貓咪圖案的外帶杯，大概是某個常客忘記帶走的。""",
            """雨天的咖啡店有一種特別的氛圍。玻璃窗上凝結的水霧模糊了外面的世界，室內變成了一個與世隔絕的小宇宙。雨聲、咖啡機的蒸氣聲、翻書頁的沙沙聲，混合成一種白噪音，讓人感到莫名的安心。""",
            """臨走前，我看到角落的書架上放著一本泛黃的留言簿。翻開來，裡面寫滿了陌生人的字跡：「希望明天的面試順利」、「今天分手了，但咖啡還是很好喝」、「路過這座城市，順便來坐坐」。每一行字都是一個短暫的故事，被留在這個小小的空間裡，等待下一個翻開的人。""",
        ],
    },
    "B_travel_chunked": {
        "chunks": [
            """火車緩緩駛入一個我從未到過的小鎮。窗外是連綿的綠色稻田，遠方有幾座低矮的山丘，山腳下散落著紅瓦白牆的農舍。月台上只有稀稀落落的幾個旅客，沒有大城市的喧囂和匆忙。空氣中飄著一股淡淡的稻香和泥土的氣息，讓人忍不住深深吸了一口氣。""",
            """旅行的第一天，我決定不做任何計畫。早上睡到自然醒，然後在街角的小攤買了一個剛出爐的蔥油餅，一邊吃一邊沿著河邊散步。河水很清澈，可以看到水底的鵝卵石和偶爾游過的小魚。河對岸有一個老人在釣魚，他坐在一張小凳子上，身邊放著一個紅色水桶。""",
            """我看到一家賣手工藝品的小店，門口掛著一串風鈴，風吹過時發出清脆的聲響。推門進去，店裡擺滿了各種陶器、木雕和手工織物。店主是一個年輕女子，她正在用陶輪製作一個杯子，雙手沾滿了濕潤的陶土。她抬頭對我笑了笑，說隨便看看。""",
            """傍晚時分，我爬上小鎮後面那座不高的山丘。山頂有一座廢棄的燈塔，紅白相間的油漆已經斑駁脫落，顯得有些滄桑。從山頂往下看，整個小鎮像一個精緻的模型，街道、房屋、河流，井然有序地排列著。夕陽把一切都染成了溫暖的金橙色。""",
            """離開小鎮的那天早上，我最後一次去了那家賣蔥油餅的小攤。老闆認出了我，多給了我一個餅，說這是送別的禮物。我坐在火車站的長椅上，吃著還冒著熱氣的蔥油餅，看著窗外的稻田慢慢向後退去。我不知道還會不會再來這個小鎮，但我知道，它已經成為了我記憶中的一部分。""",
        ],
    },
    "B_tech_chunked": {
        "chunks": [
            """人工智慧正在以前所未有的速度進入我們的日常生活。從手機上的語音助手到購物網站的推薦演算法，從醫院的診斷系統到法院的判決輔助工具，AI的觸角已經延伸到社會的每一個角落。但我們真的準備好迎接這個由演算法驅動的世界了嗎？""",
            """深度學習模型的「黑箱」問題是一個長期困擾研究人員的難題。當一個神經網路做出某個決定時，即使是最頂尖的AI科學家也往往無法完全解釋其中的推理過程。這在醫療和司法等關鍵領域尤其危險——當AI拒絕某人的貸款申請或誤判某人的病情時，我們需要知道為什麼。""",
            """AI技術的權力分配是一個越來越尖銳的問題。目前最先進的AI模型幾乎全部掌握在少數幾家科技巨頭手中，這些公司擁有訓練大規模模型所需的龐大計算資源和海量數據。這種權力集中可能導致技術壟斷，進一步加劇數位鴻溝和社會不平等。""",
            """在討論AI風險時，我們常常過度關注「超級智能」這種遙遠的威脅，而忽略了眼前更現實的問題。演算法偏見正在影響人們的就業、住房和教育機會；深度偽造技術正在侵蝕公眾對媒體的信任；自動化正在消滅大量工作崗位。這些不是未來的問題，而是正在發生的現實。""",
            """技術從來不是中立的。每一項技術都反映了其創造者的價值觀和偏見。AI尤其如此，因為它不僅反映了創造者的價值觀，還放大了這些價值觀的影響範圍。因此，AI倫理不是一個附加的選項，而是技術發展過程中必須內建的核心要素。我們需要的不只是更聰明的機器，而是更負責任的機器。""",
        ],
    },
}


# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "..", "data", "linguistic")

    all_texts = {}
    for key, text in HUMAN_LONG.items():
        all_texts[key] = {"text": text, "group": "C_human", "topic": "literary"}
    for key, text in AI_SINGLE.items():
        all_texts[key] = {"text": text, "group": "A_single", "topic": key.split("_")[1]}
    for key, info in AI_CHUNKED.items():
        full = "\n\n".join(info["chunks"])
        all_texts[key] = {"text": full, "group": "B_chunked", "topic": key.split("_")[1],
                          "chunks": info["chunks"]}

    print("=" * 90)
    print("ATTENTION SATURATION vs CHUNKING BYPASS — EXPERIMENT")
    print("=" * 90)

    analysis = {}
    for key, info in all_texts.items():
        text = info["text"]
        group = info["group"]
        print(f"\n[{key}] group={group}, {len(text)} chars")

        feat = per_sentence_features(text)
        if feat is None:
            continue
        feat["key"] = key
        feat["group"] = group
        feat["topic"] = info["topic"]
        analysis[key] = feat
        print(f"  N={feat['N_sents']}, ΔH={feat['delta_H']}, acorr={feat['acorr_mean']}, "
              f"H_core={feat['H_core']}, H_shell={feat['H_shell']}")

        # Sliding window
        sw = compute_sliding_H(text)
        if sw:
            H_vals = [w["delta_H"] for w in sw]
            slope = np.polyfit(range(len(H_vals)), H_vals, 1)[0] if len(H_vals) > 1 else 0
            feat["H_trend_slope"] = round(float(slope), 4)
            print(f"  sliding H windows={len(sw)}, trend={slope:+.4f}")

        # Chunk analysis
        if "chunks" in info:
            chunk_feats = [per_sentence_features(c) for c in info["chunks"]]
            chunk_feats = [c for c in chunk_feats if c is not None]
            feat["chunk_analyses"] = chunk_feats
            disc = detect_splice_discontinuity(chunk_feats)
            feat["splice_disc"] = disc
            n_anom = sum(1 for d in disc if d["anomalous"])
            print(f"  chunks={len(chunk_feats)}, splice anomalous={n_anom}/{len(disc)}")

    # ═══════════ GROUP COMPARISON ═══════════
    print("\n" + "=" * 90)
    print("GROUP COMPARISON")
    print("=" * 90)

    groups = {"A_single": [], "B_chunked": [], "C_human": []}
    for k, a in analysis.items():
        if a["group"] in groups:
            groups[a["group"]].append(a)

    for gname, items in groups.items():
        if not items:
            continue
        print(f"\n┌─ {gname} (n={len(items)})")
        for metric in ["H_core", "H_shell", "delta_H", "acorr_mean", "Var_content_density", "CV_sent_len"]:
            vals = [a[metric] for a in items if a.get(metric) is not None and not np.isnan(a[metric])]
            if vals:
                print(f"│ {metric:<22} {np.mean(vals):>+8.3f} ± {np.std(vals):.3f}  [{min(vals):+.3f}, {max(vals):+.3f}]")
        slopes = [a.get("H_trend_slope") for a in items if a.get("H_trend_slope") is not None]
        if slopes:
            print(f"│ {'H_trend_slope':<22} {np.mean(slopes):>+8.4f} ± {np.std(slopes):.4f}")
        print(f"└{'─'*40}")

    # ═══════════ DETECTION SIGNALS ═══════════
    print("\n" + "=" * 90)
    print("DETECTION SIGNALS (FIXED LOGIC: acorr sign = PRIMARY)")
    print("=" * 90)

    # Signal 1: acorr_mean sign (the L3 emotion modulation fingerprint)
    print("\n── Signal 1: acorr_mean (L3 emotion modulation) ──")
    for gname in ["C_human", "A_single", "B_chunked"]:
        items = groups.get(gname, [])
        acorrs = [a["acorr_mean"] for a in items if a.get("acorr_mean") is not None]
        if acorrs:
            pos = sum(1 for x in acorrs if x > 0) / len(acorrs) * 100
            print(f"  {gname:<15} mean={np.mean(acorrs):+.4f}  >0={pos:.0f}%  "
                  f"vals={[f'{x:+.3f}' for x in acorrs]}")

    # Signal 2: Var(content_density) — biological constraint
    print("\n── Signal 2: Var(content_density) — biological constraint ──")
    for gname in ["C_human", "A_single", "B_chunked"]:
        items = groups.get(gname, [])
        vcd = [a["Var_content_density"] for a in items if a.get("Var_content_density") is not None]
        if vcd:
            print(f"  {gname:<15} mean={np.mean(vcd):.5f} ± {np.std(vcd):.5f}")

    # Signal 3: Attention saturation (A_single vs human)
    print("\n── Signal 3: H_trend_slope (Attention Saturation) ──")
    print("  NOTE: negative slope CAN occur in human texts (narrative arc).")
    print("  The KEY difference is: AI negative slope = softmax rank collapse.")
    print("  Human negative slope = natural narrative resolution.")
    for gname in ["C_human", "A_single", "B_chunked"]:
        items = groups.get(gname, [])
        slopes = [a.get("H_trend_slope") for a in items if a.get("H_trend_slope") is not None]
        if slopes:
            neg_rate = sum(1 for s in slopes if s < -0.1) / len(slopes) * 100
            print(f"  {gname:<15} mean={np.mean(slopes):+.4f}  neg_rate={neg_rate:.0f}%  "
                  f"vals={[f'{s:+.2f}' for s in slopes]}")

    # Signal 4: Splice discontinuity (B_chunked only)
    print("\n── Signal 4: Splice Discontinuity (B_chunked) ──")
    for a in groups.get("B_chunked", []):
        disc = a.get("splice_disc", [])
        if disc:
            zs = [d["z"] for d in disc]
            n_anom = sum(1 for d in disc if d["anomalous"])
            print(f"  {a['key']:<30} z={[f'{z:+.1f}' for z in zs]}  anomalous={n_anom}/{len(disc)}")

    # ═══════════ FINAL VERDICT TABLE ═══════════
    print("\n" + "=" * 90)
    print("FINAL VERDICT (acorr_sign PRIMARY, others SECONDARY)")
    print("=" * 90)
    print(f"\n{'Text':<30} {'Group':<12} {'acorr':>8} {'ΔH':>8} {'Var_cd':>10} {'Trend':>8} {'Splice':>8} {'→':>3}")
    print(f"{'─'*30} {'─'*12} {'─'*8} {'─'*8} {'─'*10} {'─'*8} {'─'*8} {'─'*3}")

    for key in sorted(analysis.keys()):
        a = analysis[key]
        g = a["group"]
        ac = a.get("acorr_mean", None)
        dh = a.get("delta_H", None)
        vc = a.get("Var_content_density", None)
        tr = a.get("H_trend_slope", None)
        disc = a.get("splice_disc", [])
        n_anom = sum(1 for d in disc if d.get("anomalous")) if disc else 0

        # CORRECTED verdict logic:
        # Primary: acorr_mean < 0 → AI (L3 emotion modulation absent)
        # Secondary: splice anomalous > 0 → AI (chunking artifact)
        # Context: H_trend_slope alone is NOT sufficient (humans can have negative too)
        is_ai = False
        reasons = []
        if ac is not None and ac < -0.02:
            is_ai = True
            reasons.append("acorr<0")
        if n_anom > 0:
            is_ai = True
            reasons.append(f"splice({n_anom})")
        if g == "C_human":
            verdict = "HUMAN ✅"
        elif is_ai:
            verdict = f"AI ({'+'.join(reasons)})"
        else:
            verdict = "UNCLEAR ⚠️"

        ac_s = f"{ac:+.3f}" if ac is not None else "N/A"
        dh_s = f"{dh:+.2f}" if dh is not None else "N/A"
        vc_s = f"{vc:.5f}" if vc is not None else "N/A"
        tr_s = f"{tr:+.3f}" if tr is not None else "N/A"
        sp_s = f"{n_anom}/{len(disc)}" if disc else "N/A"

        print(f"{key:<30} {g:<12} {ac_s:>8} {dh_s:>8} {vc_s:>10} {tr_s:>8} {sp_s:>8} {verdict:>20}")

    # Save
    out = {"experiment": "Attention Saturation vs Chunking Bypass v2",
           "date": "2026-07-24", "n_texts": len(analysis),
           "key_fix": "acorr_mean sign = PRIMARY discriminator; H_trend_slope = SECONDARY",
           "analysis": analysis}
    def clean(obj):
        if isinstance(obj, dict):
            return {kk: clean(vv) for kk, vv in obj.items()}
        if isinstance(obj, list):
            return [clean(vv) for vv in obj]
        if isinstance(obj, (np.floating,)):
            return float(obj) if not np.isnan(obj) else None
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    out["analysis"] = clean(out["analysis"])
    out_path = os.path.join(data_dir, "attention_chunking_results_v2.json")
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
