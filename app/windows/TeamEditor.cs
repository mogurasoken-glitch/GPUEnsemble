using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Windows.Forms;
using static GPUEnsembleApp.Ui;

namespace GPUEnsembleApp
{
    /// <summary>
    /// Concerto mode with the team chosen by hand, on Home (2026-12-04): with the GPUs chosen by hand, a second box lets
    /// the user give each card its role (conductor, code, pictures, video, ..., or "join" another card of this PC) and the
    /// model it runs. The engine checks the team (<c>state --team</c>): what does not fit is said under the card, and the
    /// start button waits until the team can start.
    /// </summary>
    sealed partial class MainForm
    {
        /// <summary>The choices were asked to start again from the team picked by itself, once the next state is read.</summary>
        bool reseedTeam;

        /// <summary>Whether a card shows its role and model to choose (concerto mode, stopped, the team chosen by hand).</summary>
        bool EditingTeam => state != null && Settings.Conductor && Settings.ManualGpus && Settings.ManualTeam && !Held
                            && !server.Running && server.State != RunState.Ready;

        /// <summary>Under "choose the GPUs myself" in concerto mode: the box for choosing each card's role and model.</summary>
        void TeamCheck(Control col, int w)
        {
            if (!Settings.Conductor || !Settings.ManualGpus || state == null || !state.Concerto) return;
            var on = Settings.ManualTeam;
            col.Controls.Add(Check(T("各 GPU の担当とモデルも手動で決める", "Choose each GPU's role and model myself"), on, SetManualTeam));
            var text = on
                ? T("GPU ごとに担当（指揮者、コード、画像、動画など）とモデルを選びます。同じ PC のカードは「束ねる」で 1 つの担当にまとめられます。別の PC はその PC のカード全部で 1 つの担当です。指揮者は 1 枚だけです。",
                    "Give each GPU a role (conductor, code, pictures, video, ...) and a model. Cards of this PC can be joined into one member; another PC runs one member on all its cards. There is one conductor.")
                : T("オフのときは、担当とモデルを自動で組みます。オンにすると、いまの自動の組み合わせから始めます。",
                    "When off, the team is picked by itself. Turned on, it starts from the team picked now.");
            col.Controls.Add(Wrap(text, w, Small, Muted));
            if (on)
                col.Controls.Add(Row(Button(T("自動の組み合わせから作り直す", "Start again from the automatic team"), false, (s, e) => ReseedTeam())));
        }

        void SetManualTeam(bool on)
        {
            try
            {
                // the first time, the choice starts from the team shown now (the one picked by itself)
                if (on && state != null && !state.TeamManual && TeamChoice.Load().Count == 0)
                    TeamChoice.Save(TeamChoice.FromTeam(state), state.Gpus);
                Settings.ManualTeam = on;
                if (on && !System.IO.File.Exists(TeamChoice.TeamPath) && state != null)
                    TeamChoice.Save(TeamChoice.Load(), state.Gpus);
            }
            catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            // turned on, the cards are the same: only the team is checked (the team picked by itself needs the whole state)
            if (on) ReadTeam(); else ReadState();
        }

        void ReseedTeam()
        {
            try { Settings.ManualTeam = false; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); return; }
            reseedTeam = true;
            ReadState();
        }

        /// <summary>After a state is read: the choices start again from the automatic team when that was asked.</summary>
        void AfterStateForTeam()
        {
            if (!reseedTeam || state == null || state.TeamManual) return;
            reseedTeam = false;
            try
            {
                TeamChoice.Save(TeamChoice.FromTeam(state), state.Gpus);
                Settings.ManualTeam = true;
            }
            catch (Exception e) { AppendLog("[app] could not save the team: " + e.Message); return; }
            BeginInvoke(new Action(ReadState));
        }

        /// <summary>With <c>--capture</c>: the Nth list of the team chosen by hand (from 1) is opened for one more picture.</summary>
        public int OpenPicker { get; set; }

        async System.Threading.Tasks.Task CapturePicker(string folder)
        {
            Show(Page.Home);
            Refresh();
            await System.Threading.Tasks.Task.Delay(800);
            var pickers = new List<Picker>();
            void Find(Control c) { foreach (Control x in c.Controls) { if (x is Picker p) pickers.Add(p); else Find(x); } }
            Find(this);
            if (OpenPicker > pickers.Count) return;
            var picker = pickers[OpenPicker - 1];
            foreach (Control c in Controls) if (c is ScrollableControl sc && sc.Contains(picker)) sc.ScrollControlIntoView(picker);
            Refresh();
            await System.Threading.Tasks.Task.Delay(500);
            picker.Open();
            await System.Threading.Tasks.Task.Delay(1000);
            var area = Screen.FromControl(this).WorkingArea;
            using (var bmp = new Bitmap(area.Width, area.Height))
            {
                using (var g = Graphics.FromImage(bmp)) g.CopyFromScreen(area.Location, Point.Empty, area.Size);
                bmp.Save(System.IO.Path.Combine(folder, $"home-list-{OpenPicker}.png"), System.Drawing.Imaging.ImageFormat.Png);
            }
        }

        static string RoleText(string role)
        {
            switch (role)
            {
                case "conductor": return T("指揮者", "Conductor");
                case "code": return T("コード担当", "Code");
                case "reasoning": return T("推論・計算担当", "Reasoning");
                case "general": return T("一般担当", "General");
                case "drawing": return T("図面担当", "Drawing");
                case "image": return T("画像係", "Pictures");
                case "video": return T("動画係", "Video");
                case "join": return T("束ねる", "Joined");
                default: return T("使わない", "Not used");
            }
        }

        /// <summary>"GPU1 ・ RTX 2080 SUPER": a card of this PC, told apart from a card of the same model.</summary>
        static string CardText(string name)
        {
            var space = name.IndexOf(' ');
            var head = name.StartsWith("GPU", StringComparison.Ordinal) && space > 3 && char.IsDigit(name[3]) ? name.Substring(0, space) + " ・ " : "";
            return head + ShortGpu(name);
        }

        /// <summary>"GPU0" for a card of this PC (its full name when it has no number), for the short role box.</summary>
        static string CardHead(string name)
        {
            var space = name.IndexOf(' ');
            return name.StartsWith("GPU", StringComparison.Ordinal) && space > 3 && char.IsDigit(name[3]) ? name.Substring(0, space) : ShortGpu(name);
        }

        /// <summary>The planned member a card belongs to (<c>state --team</c>), else null.</summary>
        Dictionary<string, object>? MemberOn(Dictionary<string, object> g)
        {
            var name = State.Str(g, "name");
            var here = State.Flag(g, "here");
            foreach (var m in state!.TeamMembers)
            {
                var gpus = (m.TryGetValue("gpus", out var v) && v is object[] a ? a : new object[0]).Select(x => Convert.ToString(x) ?? "");
                if (gpus.Contains(name) && State.Flag(m, "here") == here && (here || State.Str(m, "pc") == State.Str(g, "pc"))) return m;
            }
            return null;
        }

        /// <summary>A card's role and model to choose, on its card on Home.</summary>
        void TeamPickers(Card c, Dictionary<string, object> g, int width)
        {
            var cards = TeamChoice.Load();
            var gpus = state!.Gpus.ToList();
            var keys = TeamChoice.Keys(gpus);
            var key = TeamChoice.KeyOf(g);
            if (!keys.Contains(key)) return;
            var here = State.Flag(g, "here");
            if (!here)
            {
                // another PC: one member on all of its cards, chosen on its first card
                var first = gpus.First(x => !State.Flag(x, "here") && TeamChoice.KeyOf(x) == key);
                if (!ReferenceEquals(first, g) && State.Str(first, "name") != State.Str(g, "name"))
                {
                    c.Controls.Add(Wrap(T("この PC の 1 枚目と一緒に、同じ担当を動かします", "Runs the same member as this PC's first card"), width, Small, Muted));
                    return;
                }
            }
            var mine = cards.TryGetValue(key, out var cc) ? cc : new CardChoice();
            // while the engine checks the last change, the lists would show the old team: wait for it
            var busy = ReadingAsked;
            var head = Label(T("担当", "Role"), Small, Muted);
            head.Margin = new Padding(0, Px(6), 0, Px(2));
            c.Controls.Add(head);
            c.Controls.Add(new Picker(mine.Role == "join" ? T("束ねる → ", "Joined to ") + CardHead(mine.Join) : RoleText(mine.Role), width,
                                      () => RoleItems(cards, keys, key, here)) { Enabled = !busy });
            if (busy)
            {
                c.Controls.Add(Wrap(T("組み合わせを確かめています…", "Checking the team…"), width, Small, Muted));
                return;
            }
            if (mine.Role == "join")
            {
                var root = TeamChoice.Root(cards, key, keys);
                var rootRole = root.Length > 0 && cards.TryGetValue(root, out var rc) ? rc.Role : "";
                c.Controls.Add(Wrap(root.Length > 0
                    ? T($"{CardText(root)} の{RoleText(rootRole)}を一緒に動かします", $"Runs the {RoleText(rootRole)} of {CardText(root)} together")
                    : T("束ねる先のカードがありません", "The card it joins is not in use"), width, Small, root.Length > 0 ? Muted : Bad));
                return;
            }
            if (mine.Role.Length == 0) return;
            var seat = TeamChoice.Seat(cards, key, keys);
            var gpu = string.Join("+", seat);
            var label = Label(T("モデル", "Model"), Small, Muted);
            label.Margin = new Padding(0, Px(2), 0, Px(2));
            c.Controls.Add(label);
            var modelName = ModelName(gpu, key, mine);
            c.Controls.Add(new Picker(modelName.Length > 0 ? modelName : T("（選んでください）", "(choose one)"), width,
                                      () => ModelItems(cards, gpu, key, mine)));
            var m = MemberOn(g);
            if (m == null) return;
            var lines = new List<(string, Color)>();
            foreach (var p in Says(m, "problems")) lines.Add((ProblemText(p), Bad));
            foreach (var p in Says(m, "warnings")) lines.Add((WarningText(p, m), Gold));
            if (!TeamChoice.IsMedia(mine.Role) && State.Num(m, "speed") > 0 && !Says(m, "problems").Any())
            {
                var info = T($"見込み {State.Num(m, "speed"):0} トークン/秒", $"est. {State.Num(m, "speed"):0} tokens/s");
                if (State.Num(m, "ram_gib") >= 1) info += T($" ・ 約 {State.Num(m, "ram_gib"):0} GB は RAM", $" · ~{State.Num(m, "ram_gib"):0} GB in RAM");
                lines.Insert(0, (info, Muted));
            }
            if (seat.Count > 1) lines.Insert(0, (T($"{seat.Count} 枚で分担", $"over {seat.Count} cards"), Muted));
            if (State.Num(m, "download_gib") > 0)
                lines.Add((T($"初回は {Gib(State.Num(m, "download_gib"))} をダウンロード", $"downloads {Gib(State.Num(m, "download_gib"))} the first time"), Muted));
            foreach (var (text, color) in lines) c.Controls.Add(Wrap(text, width, Small, color));
        }

        static IEnumerable<Dictionary<string, object>> Says(Dictionary<string, object> m, string key) =>
            m.TryGetValue(key, out var v) && v is object[] a ? a.OfType<Dictionary<string, object>>() : Enumerable.Empty<Dictionary<string, object>>();

        static string ProblemText(Dictionary<string, object> p)
        {
            switch (State.Str(p, "code"))
            {
                case "missing_card": return T("このカードが見つかりません（外したか、PC がつながっていません）", "This card is not found (left out, or its PC is not linked)");
                case "joined_remote": return T("束ねられるのは、この PC のカードどうしだけです", "Only this PC's cards can be joined");
                case "not_serving": return T("この PC はカードを貸すだけです。その PC のカードを 1 枚でも外すと、担当を任せられません", "That PC only lends its cards (with one of its cards left out, it cannot run a member itself)");
                case "same_pc": return T("1 台の PC に担当は 1 つです", "One member per PC");
                case "unknown_model": return T("一覧にないモデルです", "Not in the list of models");
                case "unread": return T("モデルの大きさをまだ読んでいません（「モデル」で一覧を更新してください）", "Its size is not read yet (update the list on the Models page)");
                case "no_fit": return T("このカードと RAM に収まりません。ほかのモデルを選ぶか、カードを束ねてください", "Does not fit this card and the RAM: choose another model, or join cards");
                case "joined_media": return T("画像係と動画係は 1 枚のカードで動きます", "The picture and video members run on one card");
                default: return State.Str(p, "text");
            }
        }

        static string WarningText(Dictionary<string, object> p, Dictionary<string, object> m)
        {
            switch (State.Str(p, "code"))
            {
                case "slow": return T($"遅くなります（見込み {State.Num(m, "speed"):0.#} トークン/秒）", $"Slow (est. {State.Num(m, "speed"):0.#} tokens/s)");
                case "cannot_conduct": return T("このモデルは、ほかの担当に仕事を頼めないかもしれません", "This model may not hand work to the others");
                case "media_big": return T("カードのメモリより大きく、RAM も使うので遅くなります", "Larger than the card's memory: it uses RAM too, and is slower");
                default: return State.Str(p, "text");
            }
        }

        /// <summary>The roles a card can take; this PC's card can also join another of this PC's cards.</summary>
        IEnumerable<PickerItem> RoleItems(Dictionary<string, CardChoice> cards, List<string> keys, string key, bool here)
        {
            var mine = cards.TryGetValue(key, out var c) ? c : new CardChoice();
            foreach (var role in new[] { "conductor", "code", "reasoning", "general", "drawing", "image", "video", "" })
            {
                var r = role;
                var note = r == "conductor" ? T("1 枚だけ", "one only") : TeamChoice.IsMedia(r) ? T("1 枚で動きます", "one card") : "";
                yield return new PickerItem(RoleText(r), note, () => SetRole(key, r, ""), on: mine.Role == r);
            }
            if (!here) yield break;
            var others = keys.Where(k => k != key && state!.Gpus.Any(g => State.Flag(g, "here") && State.Str(g, "name") == k)).ToList();
            if (others.Count == 0) yield break;
            yield return new PickerItem(T("ほかのカードと束ねる（1 つの担当を一緒に動かす）", "Join another card (run one member together)"));
            foreach (var other in others)
            {
                var o = other;
                var oc = cards.TryGetValue(o, out var x) ? x : new CardChoice();
                // a card joins a card that runs a language model (pictures and video run on one card), or one that joins none yet
                var ok = oc.Role != "join" && !TeamChoice.IsMedia(oc.Role);
                var note = oc.Role == "join" ? T("束ねられた側です", "joined itself") : TeamChoice.IsMedia(oc.Role) ? T("画像・動画は 1 枚", "pictures/video: one card")
                           : oc.Role.Length == 0 ? T("使わない", "not used") : RoleText(oc.Role);
                yield return new PickerItem(T("束ねる → ", "Join ") + CardText(o), note, () => SetRole(key, "join", o),
                                            on: mine.Role == "join" && mine.Join == o, enabled: ok);
            }
        }

        /// <summary>The models a seat can take, for the role its card has: downloaded ones first, best-ranked first.</summary>
        IEnumerable<PickerItem> ModelItems(Dictionary<string, CardChoice> cards, string gpu, string key, CardChoice mine)
        {
            var choices = state!.TeamChoices(gpu) ?? state.TeamChoices(key);
            if (choices == null)
            {
                yield return new PickerItem(T("候補を調べています…（少し待ってからもう一度開いてください）", "Reading what fits… (open it again in a moment)"));
                yield break;
            }
            if (TeamChoice.IsMedia(mine.Role))
            {
                foreach (var o in List(choices, mine.Role))
                {
                    var id = State.Str(o, "id");
                    var note = (State.Flag(o, "auto") ? T("おすすめ ・ ", "suggested · ") : "") + $"{State.Num(o, "vram_gib"):0} GB"
                               + (o.TryGetValue("downloaded", out var dl) && dl is bool b && !b ? T($" ・ DL {Gib(State.Num(o, "download_gib"))}", $" · download {Gib(State.Num(o, "download_gib"))}") : "");
                    var fits = State.Flag(o, "fits");
                    yield return new PickerItem(State.Str(o, "name"), fits ? note : T("カードに収まりません", "does not fit the card"),
                                                () => SetModel(key, id), on: mine.Model == id, enabled: fits);
                }
                yield break;
            }
            var llm = List(choices, "llm").Where(o => mine.Role != "conductor" || State.Flag(o, "conduct"))
                                         .Where(o => Settings.ShowUncensored || !State.Tags(o).Contains("uncensored")).ToList();
            if (llm.Count == 0)
            {
                yield return new PickerItem(mine.Role == "conductor"
                    ? T("指揮者として動くモデルが収まりません。カードを束ねるか、大きいカードを指揮者にしてください", "No model that can conduct fits: join cards, or make a larger card the conductor")
                    : T("このカードに収まるモデルがありません。カードを束ねてください", "No model fits this card: join cards"));
                yield break;
            }
            var have = llm.Where(o => o.TryGetValue("downloaded", out var d) && d is bool b && b).ToList();
            var rest = llm.Except(have).Take(30).ToList();
            if (have.Count > 0) yield return new PickerItem(T("ダウンロード済み", "Downloaded"));
            foreach (var o in have) yield return ModelItem(o, key, mine, download: false);
            if (rest.Count > 0) yield return new PickerItem(have.Count > 0 ? T("ほかの候補（初回にダウンロード）", "Others (downloaded the first time)") : T("候補", "Models"));
            foreach (var o in rest) yield return ModelItem(o, key, mine, download: o.TryGetValue("downloaded", out var d) && d is bool b && !b);
        }

        PickerItem ModelItem(Dictionary<string, object> o, string key, CardChoice mine, bool download)
        {
            var id = State.Str(o, "id");
            var note = T($"{State.Num(o, "speed"):0} トークン/秒", $"{State.Num(o, "speed"):0} tokens/s");
            if (State.Num(o, "ram_gib") >= 1) note += T($" ・ RAM {State.Num(o, "ram_gib"):0} GB", $" · RAM {State.Num(o, "ram_gib"):0} GB");
            if (State.Flag(o, "slow")) note += T(" ・ 遅い", " · slow");
            if (download && State.Num(o, "file_gib") > 0) note += T($" ・ DL {Gib(State.Num(o, "file_gib"))}", $" · download {Gib(State.Num(o, "file_gib"))}");
            return new PickerItem(State.Str(o, "name"), note, () => SetModel(key, id), on: mine.Model == id);
        }

        static List<Dictionary<string, object>> List(Dictionary<string, object> d, string key) =>
            d.TryGetValue(key, out var v) && v is object[] a ? a.OfType<Dictionary<string, object>>().ToList() : new List<Dictionary<string, object>>();

        /// <summary>A model's name for its id, from the seat's list, the planned member or the list of models.</summary>
        string ModelName(string gpu, string key, CardChoice mine)
        {
            if (mine.Model.Length == 0) return "";
            var choices = state!.TeamChoices(gpu) ?? state.TeamChoices(key);
            if (choices != null)
                foreach (var list in new[] { "llm", "image", "video" })
                    foreach (var o in List(choices, list))
                        if (State.Str(o, "id") == mine.Model) return State.Str(o, "name");
            var entry = state.Model(mine.Model);
            return entry != null ? State.Str(entry, "name") : mine.Model;
        }

        /// <summary>The model a card gets when its role changes: the one it has when that still suits the role, else the
        /// suggested picture or video model, else the first downloaded model of its list, else the best-ranked one.</summary>
        string DefaultModel(string gpu, string role, string current)
        {
            var choices = state?.TeamChoices(gpu);
            if (choices == null) return TeamChoice.IsMedia(role) ? "" : current;
            if (TeamChoice.IsMedia(role))
            {
                var media = List(choices, role);
                var pick = media.FirstOrDefault(o => State.Flag(o, "auto") && State.Flag(o, "fits")) ?? media.FirstOrDefault(o => State.Flag(o, "fits"));
                return pick != null ? State.Str(pick, "id") : "";
            }
            var llm = List(choices, "llm").Where(o => role != "conductor" || State.Flag(o, "conduct"))
                                         .Where(o => Settings.ShowUncensored || !State.Tags(o).Contains("uncensored")).ToList();
            if (llm.Any(o => State.Str(o, "id") == current)) return current;
            var first = llm.FirstOrDefault(o => o.TryGetValue("downloaded", out var d) && d is bool b && b) ?? llm.FirstOrDefault();
            return first != null ? State.Str(first, "id") : current;
        }

        void SetRole(string key, string role, string join)
        {
            if (state == null) return;
            try
            {
                var cards = TeamChoice.Load();
                var mine = cards.TryGetValue(key, out var c) ? c : new CardChoice();
                var keys = TeamChoice.Keys(state.Gpus);
                if (role == "conductor")  // one conductor: the card that had it becomes a general member
                    foreach (var kv in cards.Where(kv => kv.Key != key && kv.Value.Role == "conductor"))
                        kv.Value.Role = "general";
                if (role == "" || role == "join" || TeamChoice.IsMedia(role))  // the cards joined to this one have nothing to run with
                    foreach (var kv in cards.Where(kv => kv.Value.Role == "join" && kv.Value.Join == key))
                    {
                        kv.Value.Role = "";
                        kv.Value.Join = "";
                    }
                var wasMedia = TeamChoice.IsMedia(mine.Role);
                var model = role == "join" || role == "" ? mine.Model
                    : DefaultModel(key, role, wasMedia != TeamChoice.IsMedia(role) ? "" : mine.Model);
                cards[key] = new CardChoice { Role = role, Join = join, Model = model };
                TeamChoice.Save(cards, state.Gpus);
            }
            catch (Exception e) { AppendLog("[app] could not save the team: " + e.Message); }
            ReadTeam();
        }

        void SetModel(string key, string model)
        {
            if (state == null) return;
            try
            {
                var cards = TeamChoice.Load();
                if (!cards.TryGetValue(key, out var c)) return;
                c.Model = model;
                TeamChoice.Save(cards, state.Gpus);
            }
            catch (Exception e) { AppendLog("[app] could not save the team: " + e.Message); }
            ReadTeam();
        }

        /// <summary>The team chosen by hand, stopped: why it cannot start yet, in the user's words, else "".</summary>
        string TeamBlocker()
        {
            if (state == null || !state.TeamManual) return "";
            switch (state.TeamErrorCode)
            {
                case "no_conductor": return T("指揮者のカードを 1 枚決めてください。", "Choose one card as the conductor.");
                case "no_agent": return T("指揮者のほかに、担当のカードを 1 枚以上決めてください。", "Give at least one more card a role besides the conductor.");
                case "same_card": return T("同じカードが 2 つの担当に入っています。", "One card is in two members.");
                case "": break;
                default: return T("担当表を読めませんでした: ", "The team could not be read: ") + state.TeamError;
            }
            var bad = state.TeamMembers.Where(m => Says(m, "problems").Any()).ToList();
            if (bad.Count > 0)
                return T("直すところがあります: ", "To fix: ")
                       + string.Join(T("、", ", "), bad.Select(m => RoleName(m) + T("（", " (") + ProblemText(Says(m, "problems").First()) + T("）", ")")));
            return "";
        }
    }
}
