# GPUEnsemble.exe (Windows app)

A window over the planner: it shows this PC's GPUs and those other PCs lend, the models they can run,
and starts, stops and links them. The Windows zip carries it next to the launchers
(`packaging/windows/build_zip.py` builds it when the .NET SDK is installed, or takes `--app-exe`).

- C# WinForms on .NET Framework 4.8, which Windows 10 (1903+) and 11 already have: no runtime to install.
- Builds on Windows, Linux or macOS with the .NET SDK: `dotnet build -c Release` (the reference
  assemblies come from NuGet; the Windows Desktop SDK is not needed).
- It runs `python\python.exe -m gpuensemble_planner` from the zip: `state --remote auto` for what it
  shows (see `planner/src/gpuensemble_planner/appstate.py`, the contract between the two), and
  `up`, `pull` and `worker` as child processes, which end with the app (a job object).
- Japanese when Windows is Japanese, English otherwise; "English" / "日本語" below the menu switches it and
  keeps the choice in `data\app-settings.json` (`language`). `--lang ja|en` sets it for one start (pictures of both).
- `GPUEnsemble.exe --capture FOLDER` saves a picture of each page and exits (for checking the look).
  With `--start-model ID` it first starts that model, as the Start button does, asks the ready model one short
  question (the monitor has no speed before the first answer), and takes the pictures once the monitor has read
  the speed (`--start-model` alone just starts the model).
- The Other PCs page sets this PC's role, kept in `data\app-settings.json` (`role`): the app asks for it on its first start (Home page) and lends nothing before that. Auto runs
  `worker --lan --cache --serve --trust-lan` while no model runs here, stops it to start a model here (not while
  another PC uses the GPUs: the gate's "is using these GPUs" lines), and starts it again when the model ends;
  Main never lends; Lend GPUs only lends. "Link PCs on the home LAN without asking" (`trust_lan`, on by default)
  drops `--trust-lan`. "Open this app when I sign in" writes `GPUEnsemble.exe --tray` under the user's
  `HKCU\...\CurrentVersion\Run` key; `--tray` starts with the window hidden. The page also shows the PCs let in
  without asking (Refuse = `deny ADDRESS`) and the worker's notes on why other PCs cannot reach it.
- Home has a Boost switch under Start (`boost` in `data\app-settings.json`, off by default): when on, `up` gets
  `--boost`, which locks this PC's cards' clocks while the model runs (Windows asks for administrator approval at
  each start). Home shows "Boost: on" once the engine says `boost: on`, or the engine's `note: --boost:` reason
  when the clocks were not locked.
- In concerto mode, Home has a Video member switch next to the mode switch. It is saved as `video` in `data\app-settings.json` and is off by default.
  - When it is on, `state` and `up --mode conductor` get `--video auto`: one card makes videos, with MiniMax H3 where that card runs it (RTX 20-50 on Windows) and Wan 2.2 5B otherwise.
  - The team list shows that member as 動画係 / Video, and it says how much the first start downloads (`download_gib` in the state's team).
- Likewise a Picture member switch (`image`, off by default): `--image auto`, Z-Image Turbo on this PC's smallest card
  (another PC's when this PC has none free), shown as 画像係 / Pictures in the team list.
- Each card in Home's GPU list says what it runs, under its name (担当 / Runs): in ensemble mode the model and the
  layers the card holds, in concerto mode the member (role and model) and how many cards it spans; a card that holds
  nothing says 担当なし / Not used. Before a start it is the plan (担当（予定）/ Will run); in concerto mode, while the
  team runs, it follows the monitor's `member` of each card. A model that keeps part of itself in RAM says so: in
  ensemble mode as a RAM (CPU) card after the GPUs (CPU layers, or the share of an MoE model's experts in RAM), in
  concerto mode on the member's card (about the file less its cards' memory). The running team's lines at the top
  name each member's cards and PC too.
- `--monitor FILE` (with `--state`) shows Home as if a model ran, with a `monitor --json` reading from FILE, for
  pictures of the running page.
- Home's GPU list has "Choose the GPUs myself" (`gpu_choice` in `data\app-settings.json`, off by default: every
  card found, this PC's and those other PCs lend, runs models). Ticked, each card gets a "Use" box; the unticked
  ones (`skip_gpus`, kept while the choice is off too) go to `state` and `up` as `--skip-gpu NAME`, so the models
  and their plans are worked out without them. A PC with a card left out is not asked to run a whole model itself.
- Home has a context length choice under Start (`context` in `data\app-settings.json`: none for Auto, else
  32768, 65536 or 131072): Auto lets `up` pick the longest context that costs about no speed; a length is
  passed as `--ctx N` (capped at the model's own limit). While running, Home shows the context from the
  `-c N` of the engine's `starting:` line. Not offered in Concerto mode.
- Home has an Engine choice under Start for a model whose state entry says `own_engine` (this PC has a
  gpue-server and the own engine runs that model: gpt-oss, Qwen3.5-9B and the like, and Qwen4-35B-A3B and
  Qwen3.6-35B-A3B where this PC's cards hold most of the experts and the rest stay in RAM): Own engine (the default) passes `--engine auto`,
  llama.cpp (`"engine": "llama.cpp"` in `data\app-settings.json`) passes nothing. While running, Home shows
  "Engine: GPUEnsemble's own (beta)" once the engine says `note: beta: GPUEnsemble's own engine runs ...`.
  Not offered in Concerto mode.
- Colors come from `Palette.cs`: `charcoal` (warm near-black, smoky gold buttons; the default, with Windows' dark
  title bar) or `light` (the earlier near-white look), picked by `theme` in `data\app-settings.json` or
  `--theme charcoal|light` for one start (pictures of both).
- Errors in the window are written to `data\app-errors.log`.

| File | What it is |
|---|---|
| `Program.cs` | one window per folder, error log |
| `Engine.cs` | finds the zip's Python, runs the engine, parses `state` and the console lines the app reacts to |
| `Services.cs` | the long-running commands (`up`, `pull`, `worker`) and their state; `monitor --json --every 2` while a model runs (real speed, each card's memory, heat, clocks, load) |
| `MainForm.cs` | the pages (Home, Models, Other PCs, Log) and the notification-area icon |
| `Palette.cs` | the two color themes (charcoal, light) |
| `Ui.cs` | fonts, the theme in use and the drawn controls (cards, buttons, bars) |
