using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Web.Script.Serialization;

namespace GPUEnsembleApp
{
    /// <summary>What the user chose for one card in concerto mode: its role, its model, or the card it joins.</summary>
    sealed class CardChoice
    {
        /// <summary>"" (not used), "conductor", "code", "reasoning", "general", "drawing", "image", "video", or "join".</summary>
        public string Role { get; set; } = "";
        public string Model { get; set; } = "";
        /// <summary>With <see cref="Role"/> "join": the card (its key) whose member this card runs together with.</summary>
        public string Join { get; set; } = "";
    }

    /// <summary>
    /// Concerto mode with the team chosen by hand (2026-12-04: コンチェルトモード選択 → 使う GPU 選択 → 各 GPU の担当
    /// → GPU で使うモデル). The choices are kept in data\concerto-team-choice.json, card by card; the team file the engine
    /// reads (<c>state --team</c>, <c>up --mode conductor --team</c>) is written from them to data\concerto-team.json.
    /// </summary>
    static class TeamChoice
    {
        public static string ChoicePath => Path.Combine(Engine.Home, "concerto-team-choice.json");
        public static string TeamPath => Path.Combine(Engine.Home, "concerto-team.json");

        public static readonly string[] LanguageRoles = { "conductor", "code", "reasoning", "general", "drawing" };
        public static bool IsMedia(string role) => role == "image" || role == "video";

        /// <summary>A card's key in the choices and its <c>gpu</c> in the team file: this PC's card by its name, another PC by
        /// its address (that PC's worker runs one member on all its cards).</summary>
        public static string KeyOf(Dictionary<string, object> g)
        {
            if (State.Flag(g, "here")) return State.Str(g, "name");
            var endpoint = State.Str(g, "endpoint");
            var colon = endpoint.LastIndexOf(':');
            return colon > 0 ? endpoint.Substring(0, colon) : endpoint;
        }

        public static Dictionary<string, CardChoice> Load()
        {
            var cards = new Dictionary<string, CardChoice>();
            try
            {
                if (!File.Exists(ChoicePath)) return cards;
                if (new JavaScriptSerializer().DeserializeObject(File.ReadAllText(ChoicePath, Encoding.UTF8)) is Dictionary<string, object> d &&
                    d.TryGetValue("cards", out var v) && v is Dictionary<string, object> all)
                    foreach (var kv in all)
                        if (kv.Value is Dictionary<string, object> c)
                            cards[kv.Key] = new CardChoice { Role = State.Str(c, "role"), Model = State.Str(c, "model"), Join = State.Str(c, "join") };
            }
            catch (Exception) { }
            return cards;
        }

        /// <summary>Keeps the choices and writes the team file for the cards in use (<paramref name="gpus"/>, <c>state</c>'s).</summary>
        public static void Save(Dictionary<string, CardChoice> cards, IEnumerable<Dictionary<string, object>> gpus)
        {
            Directory.CreateDirectory(Engine.Home);
            var all = cards.ToDictionary(kv => kv.Key, kv => (object)new Dictionary<string, object>
            {
                ["role"] = kv.Value.Role, ["model"] = kv.Value.Model, ["join"] = kv.Value.Join,
            });
            var json = new JavaScriptSerializer();
            File.WriteAllText(ChoicePath, json.Serialize(new Dictionary<string, object> { ["cards"] = all }), new UTF8Encoding(false));
            File.WriteAllText(TeamPath, json.Serialize(Compile(cards, gpus)), new UTF8Encoding(false));
        }

        /// <summary>The cards in use, one key each (another PC once), in <c>state</c>'s order.</summary>
        public static List<string> Keys(IEnumerable<Dictionary<string, object>> gpus)
        {
            var keys = new List<string>();
            foreach (var g in gpus)
            {
                if (g.TryGetValue("used", out var u) && u is bool b && !b) continue;
                var k = KeyOf(g);
                if (k.Length > 0 && !keys.Contains(k)) keys.Add(k);
            }
            return keys;
        }

        /// <summary>The card a joined card ends at (itself when it joins none); "" when the chain leads nowhere.</summary>
        public static string Root(Dictionary<string, CardChoice> cards, string key, ICollection<string> inUse)
        {
            for (var i = 0; i < 8; i++)
            {
                if (!inUse.Contains(key) || !cards.TryGetValue(key, out var c)) return "";
                if (c.Role != "join") return key;
                key = c.Join;
            }
            return "";
        }

        /// <summary>The cards that run one member: the root card first, then the cards joined to it, in <c>state</c>'s order.</summary>
        public static List<string> Seat(Dictionary<string, CardChoice> cards, string root, List<string> keys) =>
            keys.Where(k => k == root || (cards.TryGetValue(k, out var c) && c.Role == "join" && Root(cards, k, keys) == root)).ToList();

        /// <summary>The team file (<c>conductor.parse_team</c>'s form) for the choices.</summary>
        public static Dictionary<string, object> Compile(Dictionary<string, CardChoice> cards, IEnumerable<Dictionary<string, object>> gpus)
        {
            var keys = Keys(gpus);
            var team = new Dictionary<string, object> { ["defaults"] = "auto" };
            var agents = new List<object>();
            var used = new Dictionary<string, int>();
            foreach (var key in keys)
            {
                if (!cards.TryGetValue(key, out var c) || c.Role == "" || c.Role == "join") continue;
                var gpu = string.Join("+", Seat(cards, key, keys));
                if (c.Role == "conductor")
                {
                    if (!team.ContainsKey("conductor")) team["conductor"] = new Dictionary<string, object> { ["model"] = c.Model, ["gpu"] = gpu };
                    continue;
                }
                used[c.Role] = used.TryGetValue(c.Role, out var n) ? n + 1 : 1;
                var name = used[c.Role] == 1 ? c.Role : c.Role + used[c.Role];
                agents.Add(new Dictionary<string, object> { ["name"] = name, ["role"] = c.Role, ["model"] = c.Model, ["gpu"] = gpu });
            }
            team["agents"] = agents;
            return team;
        }

        /// <summary>The choices for the team <c>state</c> shows (the one picked by itself), to start the choice by hand from.</summary>
        public static Dictionary<string, CardChoice> FromTeam(State state)
        {
            var cards = new Dictionary<string, CardChoice>();
            var gpus = state.Gpus.ToList();
            foreach (var m in state.TeamMembers)
            {
                var names = (m.TryGetValue("gpus", out var v) && v is object[] a ? a : new object[0]).Select(x => Convert.ToString(x) ?? "").ToList();
                var role = State.Flag(m, "conductor") ? "conductor" : State.Str(m, "role");
                if (names.Count == 0 || role.Length == 0) continue;
                if (!State.Flag(m, "here"))
                {
                    var g = gpus.FirstOrDefault(x => !State.Flag(x, "here") && State.Str(x, "pc") == State.Str(m, "pc") && names.Contains(State.Str(x, "name")));
                    if (g != null) cards[KeyOf(g)] = new CardChoice { Role = role, Model = State.Str(m, "model") };
                    continue;
                }
                cards[names[0]] = new CardChoice { Role = role, Model = State.Str(m, "model") };
                foreach (var other in names.Skip(1)) cards[other] = new CardChoice { Role = "join", Join = names[0] };
            }
            return cards;
        }
    }
}
