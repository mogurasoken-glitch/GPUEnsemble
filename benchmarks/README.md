# benchmarks/

計測結果のまとめを置きます。生ログは `benchmarks/raw/`（git 管理外）に保存してください。

- [`phase0-e5-turing.md`](phase0-e5-turing.md): E5 機（2080 Ti + 2080 SUPER）での llama.cpp 基準値（2026-11-14）（手順は [docs/PHASE0_BENCHMARK.md](../docs/PHASE0_BENCHMARK.md)）
- [`install-and-go-e5.md`](install-and-go-e5.md): `pull` / `setup` / `up` を空の状態から開発機で実行した結果（何も指定せずに gpt-oss-120b が選ばれ、起動してチャットできた）
- [`phase1a-e5-llamacpp.md`](phase1a-e5-llamacpp.md): プランナの配置を llama.cpp に渡した結果（手調整より生成 36% 速い。長い文脈では q8_0 の KV キャッシュで 1.3〜1.6 倍）。末尾に `recommend` の確認（開発機では gpt-oss-120b を推奨）
- [`phase2a-rpc-loopback.md`](phase2a-rpc-loopback.md): llama.cpp の RPC を同じ PC 内（127.0.0.1）で使ったときのコスト
- [`phase2b-two-sites-tailscale.md`](phase2b-two-sites-tailscale.md): 別の拠点の RTX 4090 を Tailscale 越しに借りた結果（gpt-oss-120b の生成が 6.45 → 10.7 tok/s、往復 7 ms）。翌日、ダブルクリックと同じ起動だけでつながること、貸す側が自分の分の重みを 133 秒でダウンロードすること（初回の起動が 804 秒 → 502 秒）を確認
- [`phase2c-three-cards.md`](phase2c-three-cards.md): 同じ 3 枚でほかのモデル（Qwen3-32B は 4090 だけに載って 4.8 → 25.9 tok/s、Llama 3.3 70B は 1.2 → 4.2 tok/s）と、別の PC に置いた段の通信の内訳（往復は 1 トークンに 1 回、出力の頭を別の PC に置くと約 5 ms、待つ間にメインの PC のカードがクロックを下げる、会話のキャッシュの読み戻し）
- [`clock-hold.md`](clock-hold.md): 待つ間のクロック低下の原因（NVIDIA の「パフォーマンス最大化を優先」は CUDA だけでは効かず、Vulkan などで開いているカードにだけ効く）と、`up` がカードを Vulkan で開いておく変更の確認
- [`cpu-rates-held.md`](cpu-rates-held.md): 予想速度が実測より約 20% 低かった原因（CPU の速さを、カードが待つ間にクロックを下げていた頃の計測で決めていた）と、クロックを保った状態で測り直した値（CPU の層 19.6 → 25 GB/s、エキスパート 17 → 23.5 GB/s。gpt-oss-120b の 3 枚は予想 12.2 → 約 15.1、実測 15.3〜15.5）
- [`mvp-70b-e5.md`](mvp-70b-e5.md): MVP の完了条件の確認（2026-11-17）。開発機だけで Llama 3.3 70B Q4_K_M を動かし、プランナの配置が 1.22 tok/s、手で詰めた llama.cpp の層分割が 1.23 tok/s（比 0.99）。モニタを実機で動かして見つかった点も
- [`no-gpu-main-e5.md`](no-gpu-main-e5.md): GPU のない主 PC の確認（2026-11-17）。E5 を GPU なしと見なし、llama.cpp の CPU 版から 4090 だけで Qwen3.8-27B を動かして 11〜23 tok/s（予想 25。4090 の PC で丸ごと動かすと 46）、質問ごとに 3〜5 秒の固定の待ち。CPU だけでは 1.7 tok/s。Vulkan 版でのカードの見分けも
- [`cpu-expert-types.md`](cpu-expert-types.md): Qwen3.8-Flash-Next IQ3_XXS の予想 16.4 に対して実測 9.0 tok/s だった原因（AVX だけの CPU では低ビットの i-quant 型が 1 バイトあたり MXFP4 の約 3 分の 1 の速さ）と、短いプロンプトを GPU に回す境目（このモデルでは 600 ではなく 64〜256 の間）（2026-11-25）
- [`first-token.md`](first-token.md): 短い質問で最初のトークンまで約 5 秒かかった原因（チャットテンプレートが毎回入れる 42 トークンのシステムプロンプトを CPU で読んでいた）と、`up` の温めでそれをキャッシュに入れる変更（1 問目 16 秒 → 1.8 秒、以降 1.3〜1.5 秒）。考える量（reasoning effort）ごとの答えまでの時間と正しさ（2026-11-26）
- [`e5-two-supers-rig.md`](e5-two-supers-rig.md): 2080 SUPER 2 枚になった開発機で `up` を動かした実測（gpt-oss-120b 11.79、Qwen3.8-Flash-Next IQ3_XXS 11.06、Qwen3.8-27B 7.46、Qwen3.5-9B 59.2 tok/s）と、それに合わせた `examples/rig-e5-supers.json`（CPU の密な層 30 GB/s、IQ 系の型 0.40 倍、RAM に置いたエキスパートの遅れなし）（2026-11-27）
- [`fortissimo-limit-models.md`](fortissimo-limit-models.md): ほかの PC の RAM も使って 3 台で載る限界のモデルを手作業で動かした記録（Qwen3.8-Flash-Next Q4_K_XL 5.2 tok/s、Qwen3.5-397B IQ3_XXS 2.4〜2.7 tok/s、DeepSeek V4.1 Flash 748B IQ1_S 1.9 tok/s。読み込みは 17〜21 分）。`up --mode fortissimo` の元（2026-12-04〜05）
- [`fortissimo-one-pc.md`](fortissimo-one-pc.md): DeepSeek V4.1 Flash 748B IQ1_S を RTX 4090 の PC 1 台だけで、載らないエキスパートを SSD から読んで動かした記録（3.9 tok/s、読み込み 33 秒。3 台では 1.9 tok/s、17 分 32 秒）。1 トークンあたりに SSD から読む量、RAM の上限、見積もりとの差
