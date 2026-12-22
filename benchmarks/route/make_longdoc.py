"""Makes longdoc.json (fixed seed): a 30-branch company report, a 10-turn conversation about it, 8 tool tasks."""
import json, random
random.seed(20261221)
cities = ["札幌","仙台","新潟","金沢","長野","宇都宮","さいたま","千葉","横浜","静岡","浜松","名古屋","岐阜","津","京都","大阪","神戸","奈良","和歌山","岡山","広島","松江","高松","松山","高知","福岡","熊本","長崎","鹿児島","那覇"]
surn = ["田中","鈴木","高橋","伊藤","渡辺","山本","中村","小林","加藤","吉田","山田","山口","松本","井上","木村","林","斎藤","清水","山崎","森","池田","橋本","阿部","石川","前田","藤田","小川","岡田","後藤","長谷川"]
random.shuffle(surn)
surn[cities.index("高松")] = "佐藤"  # the only 佐藤
prods = ["業務用冷蔵庫","オフィス家具","防災用品","医療用手袋","農業用ドローン","太陽光パネル"]
given = ["一郎","美咲","健太","陽子","大輔","真理","翔","恵","拓也","由美"]
fill = ["支店では毎朝ミーティングを行い、前日の問い合わせ件数と対応状況を確認している。",
 "地域の取引先との関係を重視し、年に二回の展示会を開催している。",
 "新人研修は三か月間で、先輩社員がひとりずつ指導役につく。",
 "社内の改善提案制度には昨年度も多くの提案が寄せられ、そのうちいくつかは全社に展開された。",
 "倉庫は支店から車で十五分ほどの場所にあり、在庫は毎週金曜日に棚卸しをしている。",
 "近年は電話よりもメールやチャットでの問い合わせが増えており、返信の速さを目標に掲げている。",
 "地元の高校や大学からのインターン受け入れも行っている。",
 "季節によって売れ筋が大きく変わるため、需要予測の精度を上げる取り組みを続けている。",
 "安全衛生委員会が月に一度開かれ、事故ゼロの記録を更新中である。",
 "休憩室を改装し、社員の満足度調査では前年より評価が上がった。"]
branches = []
used_staff=set()
for i,c in enumerate(cities):
    while True:
        staff = random.randint(18, 140)
        if staff not in used_staff: used_staff.add(staff); break
    sales = staff * random.randint(55, 120) + random.randint(0, 300)
    year = random.randint(1978, 2022)
    branches.append({"name": c + "支店", "city": c, "opened": year, "staff": staff, "sales": sales,
                     "manager": surn[i] + random.choice(given), "product": prods[i % len(prods)] if i % 7 else prods[(i // 7) % len(prods)]})
fill += ["営業車は全車をハイブリッド車に切り替える計画が進んでいる。",
 "取引先からの要望を受けて、納品の時間帯を細かく指定できるようにした。",
 "支店のウェブページを刷新し、問い合わせフォームからの依頼が増えた。",
 "地域の祭りには毎年ボランティアとして社員が参加している。",
 "経理の締め作業は毎月五営業日以内に終えることを目標にしている。",
 "社員の資格取得を支援する制度があり、受験費用の半額を会社が負担する。",
 "繁忙期には他支店から応援の社員を受け入れることがある。",
 "顧客満足度アンケートは年に一回、取引先の担当者を対象に実施している。",
 "支店内の会議室はオンライン会議に対応した設備に更新された。",
 "梱包材の使用量を減らすため、通い箱の利用を取引先に呼びかけている。",
 "地元の金融機関と連携して、取引先向けの経営セミナーを共催した。",
 "物流費の上昇に対応するため、配送ルートの見直しを行った。",
 "社員食堂はないが、近隣の飲食店と提携して割引を受けられる。",
 "支店のある建物は耐震補強工事を終えている。",
 "書類の電子化が進み、紙の使用量は三年前の半分以下になった。"]
fill += ["月末には支店長が全員と短い面談を行い、困りごとを聞いている。",
 "防犯カメラを増設し、夜間の警備は外部の会社に委託している。",
 "支店の入口には季節の花を飾り、来客に好評である。",
 "取引先の倒産リスクを把握するため、与信管理の手順を見直した。",
 "社内報には毎号、支店の取り組みが紹介されている。",
 "昨年は大雪の影響で数日間配送が止まったが、大きな混乱はなかった。",
 "地域の清掃活動に参加し、市から感謝状を受けた。",
 "ペーパーレス会議の導入で、会議の準備時間が短くなった。"]
def section(b, k):
    f = fill[:]; random.shuffle(f)
    prev = b["staff"] + random.choice([-9, -7, -5, -4, -3, 3, 4, 6, 8])
    extra = (f"なお、前年度末の社員数は{prev}人、取引先はおよそ{random.randint(80, 900)}社、"
             f"駐車場は{random.randint(6, 60)}台分ある。{f[10]}{f[11]}{f[12]}{f[13]}\n"
             f"{f[14]}{f[15]}{f[16]}{f[17]}{f[18]}{f[19]}{f[20]}{f[21]}\n"
             f"{f[22]}{f[23]}{f[24]}{f[25]}{f[26]}{f[27]}{f[28]}{f[29]}{f[30]}{f[31]}{f[32]}\n")
    return (f"第{k}章 {b['name']}\n"
            f"{b['name']}は{b['opened']}年に{b['city']}に開設された。{f[0]}{f[1]}\n"
            f"現在の社員数は{b['staff']}人で、支店長は{b['manager']}である。{f[2]}{f[3]}\n"
            f"主力商品は{b['product']}で、直近の月間売上は{b['sales']}万円であった。{f[4]}{f[5]}{f[6]}\n"
            f"{f[7]}{f[8]}{f[9]}\n" + extra)
doc = "株式会社ミナモ商事 支店概要集（2025年版）\n\nこの資料は全国30支店の概要をまとめたものである。各章は1つの支店を扱う。\n\n" + "\n".join(section(b, k+1) for k,b in enumerate(branches))
by = {b["city"]: b for b in branches}
mx = max(branches, key=lambda b: b["staff"])
per = max(branches, key=lambda b: b["sales"]/b["staff"])
old = sum(1 for b in branches if b["opened"] < 2000)
q3 = by["福岡"]["sales"] + by["仙台"]["sales"]
prodn = sum(1 for b in branches if b["product"] == "防災用品")
oldest = min(branches, key=lambda b: (b["opened"], b["name"]))
convo = [
 ("次の資料を読んでください。あとで質問します。\n\n" + doc + "\n\nまず、札幌支店の社員数は何人ですか？", "num", str(by["札幌"]["staff"])),
 ("社員数が最も多い支店はどこ？支店名で。", "text", [mx["name"], mx["city"]]),
 ("福岡支店と仙台支店の月間売上を合計すると何万円？", "num", str(q3)),
 ("2000年より前（1999年以前）に開設された支店はいくつ？", "num", str(old)),
 ("社員1人あたりの月間売上が最も高い支店はどこ？", "text", [per["name"], per["city"]]),
 ("支店長の姓が「佐藤」の支店はどこ？", "text", ["高松"]),
 ("全30支店の社員数を合計すると何人？", "num", str(sum(b["staff"] for b in branches))),
 ("主力商品が防災用品の支店はいくつ？", "num", str(prodn)),
 ("最初に聞いた支店の社員数は何人でしたか？", "num", str(by["札幌"]["staff"])),
 ("3つ目の質問の答え（2支店の売上合計）を2倍すると何万円？", "num", str(2*q3)),
]
tasks = [
 ("大阪支店と名古屋支店の社員数の差は何人？", "num", str(abs(by["大阪"]["staff"]-by["名古屋"]["staff"]))),
 ("那覇支店の支店長の名前は？", "text", [by["那覇"]["manager"]]),
 ("広島支店・岡山支店・松江支店の月間売上の合計は何万円？", "num", str(by["広島"]["sales"]+by["岡山"]["sales"]+by["松江"]["sales"])),
 ("九州・沖縄の5支店（福岡、熊本、長崎、鹿児島、那覇）の社員数の合計は？", "num", str(sum(by[c]["staff"] for c in ["福岡","熊本","長崎","鹿児島","那覇"]))),
 ("開設が最も古い支店はどこ？", "text", [oldest["name"], oldest["city"]]),
 ("京都支店の社員1人あたりの月間売上は何万円？小数第1位まで（第2位を四捨五入）。", "num", str(round(by["京都"]["sales"]/by["京都"]["staff"], 1))),
 ("こんにちは。ツールの使い方を簡単に教えて。", "free", None),
 ("社員数が100人を超える支店はいくつ？", "num", str(sum(1 for b in branches if b["staff"] > 100))),
]
out = {"system": "あなたは社内資料に詳しいアシスタントです。質問には資料や道具で確かめてから答えます。数値や短い語で答えられる質問には、回答の最後の行に「答え: 」に続けて答えだけを書いてください。",
       "branches": branches, "document_chars": len(doc),
       "conversation": [{"user": u, "kind": k, "answer": a} for u,k,a in convo],
       "tasks": [{"user": u, "kind": k, "answer": a} for u,k,a in tasks]}
json.dump(out, open("/home/user/gpuensemble-dev/benchmarks/route/longdoc.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(doc), mx["name"], per["name"], old, prodn, oldest["name"], [c["answer"] for c in out["conversation"]])
print(sum(1 for b in branches if b["manager"].startswith("佐藤")))
