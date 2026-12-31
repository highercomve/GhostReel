# Changelog

All notable changes to GhostReel. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/) while the project is 0.x (minor = features, patch = fixes).

## [Unreleased]

### Added

- **Word-by-word captions** (Cut tab, off by default; `captions.words`): one to three words at a time, the word being
  said lit in a colour you pick (`captions.highlight`). Times come from the transcript's own word times; a video
  transcribed before those existed gets them estimated from word length, so transcribe it again for exact ones.
- **Zooms on the speaker** (Cut tab, off by default; `zooms`): small steps closer (12 %, 25 %) and back at sentence
  starts while someone talks on screen. Faces stay whole; b-roll, shared screens and hand-drawn crops are left alone.
  Each clip can have its own zoom or none (Clip tab; a clip's `zoom`). The viewer, renders, FCP7 XML and OTIO agree.
- `review_render` compares every frame of a render and lists pictures on screen for five frames or fewer, black
  frames included, with the cut they sit at.

### Changed

- The editing instructions every model gets now ask for a story before clips: five lines (situation, want, obstacle,
  change, result), beats joined by "but" or "therefore", the best point second, an ending that echoes the opening, and
  never a new order that changes what someone meant.

### Fixed

- A vertical cut drafted in the chat stays vertical: when the final answer said nothing about shape, the cut was saved
  in the project's shape. The answer can now say it, and what it leaves out (shape, framing, captions, title and card
  styles, zooms) stays as the cut had it.
- FCP7 XML: where a clip changes framing, the picture now cuts in Premiere instead of gliding from one crop to the next.

## [0.17.0] — 2026-11-16

### Added

- **Export for Premiere**: one action writes a `.zip` a co-worker can open in Adobe Premiere — the
  cut as Final Cut Pro 7 XML (File > Import) and OpenTimelineIO (Premiere 26+), the footage in
  `media/`, the latest preview render, and a README with the steps for macOS and Windows. The
  footage is either the parts the cut uses plus 2 s handles each side, re-encoded so every cut
  stays frame-accurate, or the whole source files untouched; the choice is remembered. Agents get
  it as `export_script` with `format: "premiere_package"`.
- A beat's voice-over bed has its own **volume** (`gain_db`): a speaking clip turned into a bed
  takes its volume with it, the inspector shows a bed volume slider, and renders, the live viewer
  and both timeline exports play it.

### Changed

- **FCP7 XML is written the way Premiere writes it**: the sequence carries the cut's frame size (a
  9:16 cut imports vertical), every source file describes its streams, picture and sound are
  linked, audio names the track it plays, paths use `file://localhost/`, and no clip runs past the
  end of its file. Reframing (follow speaker, fixed crops) exports as keyframed Basic Motion, and
  volume as Audio Levels. OTIO carries volume, sizes and framing in metadata and reads back
  unchanged in OpenTimelineIO 0.18.
- Linux builds need glibc 2.39 or newer (Ubuntu 24.04, Debian 13, Fedora 40). On Intel Macs, face
  and speaker matching need macOS 13.4 or newer (the app still runs on 12).

### Fixed

- Releases build again: 0.15.0 and 0.16.0 never published. Linux builds on Ubuntu 24.04, Intel Macs
  bundle their own ONNX Runtime 1.23.2 (Microsoft no longer ships newer Intel builds), and stale
  sidecar copies no longer stop the Apple Silicon build.
- MCP connections: reads are never answered from a cache or refused as repeats (other writers —
  the app, the indexer, other clients — change the data), and a delete refreshes reads like a save.
- A session tied to a project can no longer reach another project's scripts, trash or footage
  through their ids (`get_script`, `apply_fix`, `read_cut`, renders, exports, `restore_trash`,
  `check_clips`, `save_clips`), and `save_script` drops footage from outside the project even with
  `repair: false`.
- A tool event half written by an agent's MCP process is no longer lost; a long chat turn that runs
  out of room also shortens old tool-call arguments.
- Putting the speaker's face before a b-roll beat no longer repeats footage another beat plays (the
  repeat check then dropped the speaker's own clip); a clip whose first sentence alone is too long
  is never stretched past where it ended; every clip dropped for having under a second of footage
  is reported.
- An agent resting after a used-up quota is reported as resting even when its CLI isn't installed.
- A `"dry_run": "true"` string no longer counts as a real save.

## [0.16.0] — 2026-11-15

### Added

- **One finish chain** (`finish/`): every saved cut — a chat turn, an MCP `save_script`, `apply_fix`
  or `read_cut`, a clip run, `script import` — goes through the same deterministic passes in the
  same order (sentence edges, speech breaths, audio beds and faces first, cut placement, fit to the
  target, closing hold). Callers differ only in a profile, never in the passes, and a finished cut
  finished again comes out unchanged. Edges an editor pinned (an `exact` clip, an edge on a word)
  are never moved.
- **A breath after a voice under b-roll**: when a beat's voice runs as a bed under b-roll and the
  beat ends on b-roll, that shot runs on muted for `broll_breath_s` (default 2 s, 0 turns it off)
  before the next beat speaks, so two voices don't land on each other. Never after a face (someone
  seen talking with no sound) and never on the closing beat, which has its own hold.
- Clip and bed ranges take seconds as well as sentence ids (`"15.75"`, `"412s"`, a number), and a
  clip whose sentence ids belong to another video is moved to that video (or, muted, keeps its
  pictures) with a note instead of refusing the whole draft.
- The inspector has a **Volume** slider per clip (-24 to +24 dB, applied on top of the export's
  levelling), and the live viewer plays it.
- A new cut can choose its shape (Auto, 9:16, 1:1, original) next to the presets, and the Scripts
  panel can switch the writing agent.

- **Manifest** (`get_manifest` tool): everything the index measured about a video on one clock —
  chapters with summaries, each sentence with its speaker and the measured silence before and after
  it, each change of picture with every face on screen (centre, height, how much it moves or
  resizes, how long it is on screen, how often it touches the frame's edge), keyframe descriptions
  and on-screen text, and stretches where the camera shakes past the video's own limit. It reports
  measurements, never verdicts: what to use is the editing agent's call. `frames` (changes, all,
  none) and `words` set how much it carries; `get_transcript` stays as the words alone.
- **Section cards**: a beat's `card` plays a plain full-screen title before its clips (2 s on black
  unless the card or the cut's `card_style` says otherwise). Cards take time on the timeline in
  renders, the live viewer, captions, `read_cut` and the length check, and export as named gaps in
  OTIO. `save_script` takes `section_cards: true` to write them — one before each beat that moves to
  another chapter, titled after it — and the editor has a **Section cards** switch on the Cut tab;
  generated cards are refreshed when generated again, edited ones are kept.

- **Speech activity** indexing stage (`speech`): finds where people speak from the audio
  itself and stores it once per video (`speech_regions`, schema v22). The video's chosen audio
  track is streamed through ffmpeg at 16 kHz mono, measured in 10 ms frames, and voiced where
  it rises above an adaptive threshold (a rolling noise floor and speech level, so a speaker
  12 dB off the microphone is still found), with hysteresis, no blips under 60 ms and pauses of
  80 ms or more kept. Existing projects get it pending: **Index now** fills it in, or run
  `ghostreel speech --project NAME` (`--force` to measure again). It has a row and a
  checkbox in the Project menu.
- Cuts are placed on the sound: as the last pass of the repair chain (imports, clip runs, the
  chat and `save_script`), a speaking clip or audio bed ends `speech_overrun_s` after its last
  word but at least `script.cut_guard_s` (0.12 s) before the next voice, opens
  `script.cut_lead_s` (0.15 s) before its first, rounds the end down and the start up to the
  cut's frames, moves at most `script.cut_max_move_s` (0.8 s), and keeps the closing hold muted
  and attached to the shot. `script.cut_to_speech = false` turns it off.
- **Edit by sentence.** Every transcript segment has an id the model can quote, `s<segment id>`
  (`s412`; the row id, so it is unique in the library and a sentence of another video is
  recognised). `get_transcript` is now one line per sentence, `s412 [12:03.4 Freddy off-mic] words`
  (JSON keeps `id` and `speaker`). A clip or audio bed may be written `{video_id, from: "s412",
  to: "s418"}` instead of seconds, in `save_script`, `script import`, the chat's drafts and the
  app's editor: code resolves it from the first sentence's start to the last one's end, the
  normal repair chain places the exact cuts on the speech, and the clip keeps both its seconds and
  its range. A sentence of another video, a `from` after its `to`, an unknown id or half a range is
  an error that says how to fix it.
- **`get_outline`**: the project in one call, a few thousand tokens for a 70-minute episode
  (7.6k characters on the test fixture): videos, people, glossary and each video's chapters with
  title, summary and standout lines. It reads the new **Chapters** stage (`chapters`, schema
  v24): each speech video is split where the stored embeddings say the subject changes (chapters
  of 90 s to 10 min; by length at the longest pauses when there are no embeddings) and titled and
  summarised by the configured chat model; with no model they are stored with their first
  sentence as the title and `ghostreel chapters --refresh-titles` titles them later. Existing
  projects get it pending: **Index now**, the Project menu row, or `ghostreel chapters --project
  NAME`.
- **`read_cut`**: reads a cut back as text without rendering it. Per beat and clip it gives the
  words heard (edge words the cut is on or through marked), who speaks, who is on screen (from
  the same per-moment scenes as `get_scenes`; how a 9:16 or 1:1 crop frames it), a flag for each
  cut from the measured speech (clean in silence, clips the last word, next speaker leaks in,
  starts mid-word), the running time, the total against the target and the check's issues with
  their fixes. It takes a `script_id` or a draft `script`.
- The check judges cut edges from the speech stage when a video has it: a cut in the silence
  after the last word and a guard before the next voice is clean and says nothing (it used to
  report "cut lands on the last word; hold ~1 s" for a correctly placed cut, and an agent that
  followed the hint added holds that broke speech and mute). Only a clipped word, a leak or a start
  inside a word is flagged, with the same words as `read_cut` and a fix that places the cut.
  Videos without measured speech keep the transcript's hint.
- `get_frames` with times returns the exact frame at each time (decoded from the playback
  proxy or the source and kept under `frames/exact/`), not the nearest keyframe; `exact: false`
  asks for the keyframe. Every picture has a name of its own, `v104_t2799400ms.jpg`, in the
  result and next to its caption.
- `export_script` takes `format: "mp4"`: the full-size video through the same render as a clip
  set's export (titles and captions burnt in, loudness matched), also `ghostreel script export
  --format mp4`. `preview_script` and `export_script` say which is which.
- Word timings: the local speech helper writes whisper's token timestamps, grouped into words,
  and the server path asks for `timestamp_granularities[]=word`; they are stored per sentence
  (`transcript_words`, schema v23) and `from: "s412@3"` / `to: "s412@5"` cuts at a word, put on the
  nearest edge of the measured speech. Videos transcribed before this have none (redo
  `transcribe` to get them), and an engine that gives none leaves the video without: the error says
  so and the whole sentence is the finest cut.
- The editor prompt, the clip worker and orchestrator prompts and the MCP instructions steer a
  workflow (outline first, read the chapters that matter, clips by sentence id, `read_cut`, then
  preview), say what code guarantees (the exact cut points, breaths, holds and framing) and give
  the editorial rules (a hook in the first 3 s, one idea per beat, end on a complete thought,
  faces when someone speaks, J/L cuts through beds, no screen share in 9:16 unless it is the
  point) and the cost rule (text before pictures).

### Fixed

- The MCP server no longer runs out of saves: it kept one tool session for its whole life, so its
  per-turn limits (20 saves, 60 reads of a tool) locked a long external session out of
  `save_script` until restart. Its session has no turn quotas now, and a save clears remembered
  read answers, so `list_scripts` after a save shows the new version.
- A session scoped to a project refuses a `project` argument naming another project.
- Long chat turns that make room in the context replace old tool results with a stub instead of
  deleting them (an answered tool call without its result is refused by OpenAI-compatible
  servers), and the empty-search hint no longer lands between a tool call and its results.
- A draft the finish passes empty is no longer saved as an empty cut; the earlier cut stands.
- An audio bed inferred from a speaking clip keeps the clip's chosen audio track, and a clip
  deliberately silenced (no tracks) neither becomes a bed nor hushes narration as if it spoke.
- Pinned pictures count as fixed length when a cut is fitted to its target, so the others are
  trimmed enough; pinned clips under 1 s survive the clamp to the footage.
- The closing picture is never taken from a video excluded from the project.
- A clip run keeps its checked picks when checking the orchestrator's repair fails, and a stopped
  run stops the orchestrator's turns at once instead of waiting out their timeout.
- Rebuilding a video's sentences can no longer lose its model-titled chapters.
- The chat log writes images as a size placeholder instead of their base64 data on every round.
- MCP tool errors are no longer wrapped in a second `{"error": …}`.

- A tag question talked straight through ("…10 dólares episodio, ¿ok? En API de Opus…") no longer
  splits the thought into two sentences, so a clip cannot open on its second half. `read_cut` and the
  save checks say when a clip opens on the rest of the sentence before it, and no longer call a tag
  ("¿ok?", "right?") an unanswered question.
- A sentence boundary is no longer moved onto a pause on the far side of a timed word, and a clip's
  lead-in no longer reaches back into the previous sentence's last word.
- `get_scenes` and framing no longer take a screen share for a two-shot: a conferencing layout
  with tall participant tiles down one side (two tiles of 23% of the frame, taller than a
  "framed" face) and one with a pair of small tiles in a row under bigger faces on the shared
  screen both read as two-shots, which merged 2158-3858 s of the test podcast into one stretch
  and hid its screen shares. Camera tiles now decide, and a screen share of 3 s or more survives
  a long range as it does a narrow one.
- A clip's end no longer snaps to the next speaker's first word (nor its start to the
  previous speaker's last): `snap_to_segments` takes starts for starts and ends for ends. A
  saved cut ending at 12.86 s as the next speaker came in at 12.86 s played the attack of his
  first word.
- The render no longer silences speech at the end of a clip. The fade out began where the
  transcript said the speech ended, and everything after it was zero: when Whisper's end was
  early, or the clip ran into more speech, up to 2 s of real speech were erased and a hold
  after the last word played digital silence. The fade is now the last `audio_fade_s` of the
  clip and never starts before the last voiced sound in it (with the speech stage run); the
  closing hold plays the room's sound when no one speaks in it. Proxies built with the old fade
  are not reused.

## [0.15.0] — 2026-11-11

### Added

- Generate clips: a new **Clips** cut type mines short, self-contained moments from every
  selected video of a project and saves them as a clip set.
  - Code finds sentence-bounded candidates, avoiding off-mic lines, holes in the transcript
    and shaky stretches.
  - Workers score them in parallel, and an orchestrator picks the best and writes each hook.
  - Code checks, frames and saves the result.
  - The set opens as a grid where each clip is accepted or rejected, then the accepted clips
    are exported as full-size MP4s.
  - The CLI has `ghostreel clips`, and MCP has `generate_clips`, `find_clip_candidates`,
    `check_clips`, `save_clips` and `list_clip_sets`. The guide has a diagram of the pipeline.
- Agents: workers and the orchestrator can each be the built-in model, a model server or a
  coding-agent CLI. Several agents share the jobs by priority, and an agent that is busy or out
  of quota rests while the others carry on. `ghostreel agents` and MCP `list_agents` list them.
- One tool set everywhere: Sonar, clip workers, the clip orchestrator and MCP agents call the
  same GhostReel tools, defined once. Tool calls have no budget by default; a cap is optional
  in Settings.
- Faces, speakers and people: new indexing stages find face tracks, who speaks when (voice
  embeddings), and the people across a project. Names are kept across re-runs, and duplicates
  can be merged. There is a People tab, plus MCP `get_faces`, `get_people`, `set_person`,
  `merge_people`, `get_speakers` and `get_scenes`.
- Vertical framing for 9:16 and 1:1:
  - The crop follows whoever is speaking, or stacks two people.
  - A screen share is shown on top of the speaker's camera, and empty shots are fitted over a
    blurred copy of themselves.
  - The live player shows the same crop the render uses.
  - MCP `preview_crop` shows a planned crop.
- Speech captions, burned into renders with an `.srt` beside them, and text overlays in the
  editor.
- Project glossary: terms Whisper should spell correctly, used as its prompt and to correct
  known mis-hearings. It can be re-applied to stored transcripts without re-transcribing.
- Recently deleted: deleted cuts and clip sets go to a trash for 30 days, with an undo right
  after a delete. The CLI has `ghostreel trash`, and MCP has `list_trash` and `restore_trash`.
- Database backups: a snapshot at startup and every six hours while the app runs, keeping one
  per day for the last week.
- The run log keeps every step of a run, with links to what it made and their current state.
  A clip run also records which tools each worker and the orchestrator called.

### Changed

- Exports render at the cut's full size. Only previews stay at the light preview size.
  `ghostreel script preview --full` and MCP `preview_script` with `full_size` render full
  size too.
- When GhostPen is running, GhostReel asks it to free its GPU models before loading its own
  model, leaving alone any model the run is using from GhostPen. A local run then stays on the
  GPU instead of falling back to the CPU.
- The window remembers its size and position.
- Renders written into a watched folder are no longer indexed as footage.

### Fixed

- Confirmation dialogs in the desktop app. WebKitGTK answered `confirm()` with "yes" without
  showing anything, so a delete happened on the first click. Every question now goes through
  the native dialog, and the browser build keeps the browser's dialogs. A lint check keeps it
  that way.
- A model is paired with the image projector beside it, not the first file of that name. A
  9B model loaded with a 27B projector failed with an `n_embd` mismatch.
- A new version of a cut no longer joins a deleted clip set, and a deleted clip keeps its place
  in its set.
- Purging the trash removes old preview files, so a cut that reuses an id never shows another
  cut's preview.
- The cut list, the Sonar panel and the clip grid fit their columns, and 9:16 thumbnails show
  the planned crop.
- A clip's target length includes its closing hold, so a new clip no longer starts over its
  target.

## [0.14.0] — 2026-11-06

### Added

- The Scripts tab is rebuilt as an editor workspace: a left panel with Cuts, Beats and Media,
  a center live viewer (playback without rendering a single frame), a right inspector, and a
  bottom zoomable timeline with filmstrip thumbnails, a frame ruler, target-length markers
  and an overrun warning. Clips move, trim, split and copy on the timeline (drag or
  keyboard), timecode fields accept `mm:ss.ff`, and `?` opens a shortcuts sheet.
- Multi-track audio: every audio track a clip can play is its own timeline layer. A clip
  chooses which of the file's tracks play, tracks can be muted or soloed, and a muted clip
  keeps its block on the timeline so the silence reads as an undoable choice. Track sound
  streams through the media route, per-track level meters show dB with silent stretches
  flagged, and OTIO/FCP XML export carries the track choices.
- Sonar chat logs: every turn, tool call and answer is stored per session
  (`logs/chat/<session>.jsonl`), viewable in the app with a header per turn (backend, model,
  tool), downloadable from the web UI, and clearable like the other storage kinds. API keys
  are redacted from the log.
- Script chat can run through a CLI agent (Codex and friends) as its brain: the agent's
  models are listed on the Models page, tool rounds are capped (`max_tool_rounds`, clamped
  to 100), and research tool calls are summarized under the answer instead of dumped raw.
- The Models page discovers models installed by other apps (LM Studio and the configured
  search roots) and can adopt them as the app's vision/chat model, with warnings when a
  model has no image projector or is an embeddings-only file. An "Available models" section
  lists downloadable rows directly instead of showing an empty body.
- Search: a dedicated search window (`?window=search`) with per-hit match explanations,
  cleaned excerpts (index labels and shot classifications dropped, repeated terms deduped,
  adjacent match chips merged, truncation marked with an ellipsis) and "open in project"
  badges on each hit. Substantive-only transcript lines filter out filler.
- The Storage page counts chat logs alongside proxies, keyframes, previews, chat images,
  exports and temp files, and can clean each kind separately.
- The Status page reports each role's readiness (backend, model, capability) and points at
  the Models page entry that resolves what is missing.

### Improved

- Editor polish from a ten-round design review: the inspector ends on a complete row
  boundary, contains its destructive controls, and names every timeline audio cell even at
  small window sizes; the remix of settings and version strings de-duplicates what the
  Status page shows.
- `ghostreel doctor` reports, per role, which model pattern is missing instead of one line
  per failure, and names the selected whisper model file.

## [0.13.2] — 2026-10-21

### Improved

- Indexing talks to one persistent Whisper worker instead of starting `ghostreel-asr` for
  every video, so the model loads once per run rather than on each clip. When transcription
  fails, the worker is released and the schedule falls back to the isolated helper it used
  before, without leaking GPU memory.
- Off-mic level measurement reads the audio the transcription decode already produced
  (mono tracks), instead of seeking the source with a separate ffmpeg per transcript line.
  On a 96-video project that stage went from 17 s to 0.6 s with identical off-mic flags.
- Speech levels now measure each stereo channel's energy before mixing, so
  opposite-phase channels can no longer cancel into a false "off-mic" reading.

## [0.13.1] — 2026-10-21

### Added

- MCP tools for agents that write the edit themselves, without GhostReel's chat model:
  `list_videos` gives the library at a glance (category, camera, speech, what each video
  shows), `get_frames` returns the keyframe pictures, and `get_steadiness` says whether a
  stretch is shaky and where the nearest steady one is.
- `get_transcript` reads several videos at once and marks off-mic (interviewer) lines, or
  drops them. `save_script` takes `dry_run` to check a script without saving it, and a beat's
  `bed` to lay an interview's audio under muted b-roll.
- The guide explains how to add the MCP server to Claude Code, Claude Desktop, Codex,
  Antigravity and OpenCode, and lists every tool.

### Changed

- `search` over MCP says when it fell back to keywords because the embedding model is
  unavailable.
- The website deploys after each release, from the release tag, instead of on every push,
  so the guide describes the app people can download. Its headings can be linked, and the
  "On this page" entries are links.


### Added

- Vulkan builds for Windows and Linux alongside CUDA, supporting compatible AMD, Intel
  and NVIDIA GPUs with a Vulkan 1.2-capable driver. Both speech and vision/chat helpers
  use the selected backend; Vulkan installers have `_vulkan` in their filenames.
- GPU backend selectors on the website's download cards, with direct links and file sizes
  for each available variant. Install and source-build notes describe the Vulkan requirements.

### Improved

- Qwen3.5 9B is the default for frame descriptions and script chat on all platforms,
  using GGUF with a projector on native backends and the pinned MLX bundle on Apple Silicon.
  CI validates both Qwen variants.
- CI caches compiled helpers separately by platform/backend and reuses them across release
  version bumps. Keys track helper sources, vendored bindings, transitive locked dependencies,
  toolchains, build settings and SDK versions. Vulkan SDK downloads are also cached, and
  exact helper cache hits skip native compilation and SDK setup.
- Signed updates preserve the installed CUDA or Vulkan backend using separate updater targets.
- Vulkan helper builds use portable CPU fallback settings, and staging removes stale CUDA
  runtimes before packaging a Vulkan build.

### Fixed

- Windows release upload failures now trigger the existing retry handling.

## [0.12.0] — 2026-10-21

### Added

- Storage page (and `ghostreel storage`): how much space proxies, keyframes, script previews,
  chat images, exports, models and the database take, overall and per project. Each kind can be
  cleared everywhere or for one project, "Clear all caches" removes what is rebuilt on demand,
  "Clean up unused" removes files nothing uses (footage no project watches, deleted scripts and
  chats, playback proxies in the pre-0.9 format), the database can be compacted, and a project
  can be deleted together with everything made for it.

### Fixed

- Deleting a project with its indexed data now also removes its playback proxies and chat
  images, and reports the space its keyframes freed.

## [0.11.0] — 2026-10-15

### Added

- Project search can be restricted to selected videos or a watched folder. The library supports
  checkboxes, Shift-click ranges, selecting all visible rows, and mouse drag selection in
  selection mode, with a visible search scope and a clear-selection action.

### Fixed

- macOS CI creates signed DMGs directly from a staging folder, avoiding temporary
  mounted images that could fail to detach with a `Resource busy` error.
- Scoped keyword and semantic retrieval apply file/folder filters before candidate limits;
  unrelated footage cannot crowd selected clips out of search results. Scoped results use the
  matching folder's file path, including videos with copies in multiple watched folders.

## [0.10.0] — 2026-10-15

### Added

- Script-chat composer shows the tool-call budget beside the brain selectors, so the research
  limit settable in Settings is adjustable directly in chat.

- Every new script-chat answer records its actual model, token count, generation speed, and
  total time. Server rates include request time when separate decode timing is unavailable.
- AgentWorld 35B-A3B GGUF model discovery/download and a RAM-expert slider for hybrid inference.

### Improved

- Local script agents allow 30 research tool calls by default, count planning replies separately,
  and inspect proposed shot and quote ranges before evidence-based draft review. Incomplete
  coverage is reported explicitly, and Settings exposes the research limit.

- Hybrid MoE inference uses a resident CPU thread pool and resident host expert buffers.
  On RTX 4070, AgentWorld Q4_K_XL measured 55.3 decode tokens/s at an allocated 128k context
  with 32 of 40 expert blocks in RAM (short-prompt benchmark, not a full-context throughput claim).

- Project workspaces use the available window width; the library gives filenames room and scrolls
  horizontally in small windows instead of squeezing metadata columns.
- Local llama.cpp inference fits GPU layers and MoE experts to available memory, supports explicit
  expert-block offload, and exposes flash attention in script Settings.
- Script chat budgets against the actual loaded context, reserves output with tokenizer counts,
  and compacts old exchanges. Text inference reuses prompt prefixes across tool rounds, including
  Qwen3.5 recurrent state via bounded checkpoints.
- Local contexts respect the model's trained limit, retry smaller allocations, and fall back to
  f16 KV storage when automatic quantized attention cannot initialize.
- Opt-in NVIDIA hardware checks cover flash attention, 32k contexts, automatic and explicit MoE
  placement, real GPU memory use, and structured script generation; validated on an RTX 4070.

### Fixed

- Local agent tool calls enforce the shared argument schemas, including numeric video IDs,
  instead of accepting arbitrary objects.
- Preserve GPU projector and KV-cache offload when llama.cpp auto-fit returns its full-offload
  sentinel. Explicit MoE placement also matches fused gate/up expert tensors.

## [0.9.0] — 2026-10-14

### Added

- Global material search in a separate window, with project links and in-app clip previews.
- Automatic video categories, manual overrides, category filtering, and a reviewed on-disk
  organization plan that moves companion sidecars with footage.

### Fixed

- Search thumbnails, keyframe strips, and script images use the local HTTP media server to
  avoid WebKit blocking asset URLs. Search falls back to the nearest available keyframe.
- Playback copies show real encoding progress, share concurrent requests safely, and reject
  cached copies whose media data fails decoding. Proxy cache keys include the configured
  vision-sampling resolution; playback copies preserve aspect ratio and use that longest edge.
- Organization refuses destination overwrites and category paths outside watched folders,
  rolls back video moves after database errors, and keeps long filesystem work off the UI thread.
- Cross-project preview navigation waits for project data, older search responses cannot replace
  newer results, and automatic category ties are deterministic.

## [0.8.1] — 2026-10-06

### Added

- “Check for Updates…” in the macOS GhostReel menu (⌘U), opening the existing updater
  and checking immediately.

### Fixed

- Update checks and installation progress remain available when navigating between pages.
  Repeated menu clicks cannot start overlapping checks or interrupt an installation.

## [0.8.0] — 2026-10-05

### Added

- MLX vision and script chat on Apple Silicon, with a bundled Python/Metal runtime and
  automatically selected, revision-pinned MLX model downloads. Complete model folders support
  resume, installation checks, and removal. Whisper and embeddings retain their existing engines.
- Apple Silicon model catalog for Qwen2.5-VL 3B/7B, Gemma 3 4B, and Qwen3.5 9B; the old
  Bonsai vision default migrates to Qwen2.5-VL 3B. Intel Macs, Linux, and Windows retain GGUF.

### Changed

- The Apple Silicon installer now requires macOS 14+ for MLX; Intel still supports macOS 12+.

### Fixed

- Multi-word searches rank exact phrases first, then matches containing every meaningful
  query term, before partial matches. Repeated partial matches cannot overwhelm a phrase when
  grouped into moments. Project and media-kind filters apply before keyword candidate limits.
- macOS signing cleanup cannot wait indefinitely on the trust service: commands have individual
  timeouts, sudo runs without prompting, and the cleanup step has a two-minute limit.

### Installation notes

- Apple Silicon installers require **macOS 14 or later**; Intel installers require **macOS 12
  or later**. The MLX runtime is bundled, so no Python installation is needed.
- macOS installers remain self-signed. Drag GhostReel into Applications and approve the first
  launch in **System Settings → Privacy & Security → Open Anyway**.
- MLX initially describes frames serially to bound memory usage. Structured JSON replies skip
  free-form reasoning. No performance improvement over llama.cpp is claimed without benchmarks.

## [0.7.2] — 2026-10-05

### Added

- **macOS installers** for Apple Silicon and Intel, built natively in CI. The DMG includes
  GhostReel, FFmpeg/ffprobe, and the transcription and language-model helpers; no Homebrew
  installation is needed to run the app. Requires macOS 12 or later.
- **Metal acceleration** for local Whisper transcription and llama.cpp vision and chat on
  supported Macs. Local helper builds select Metal automatically on macOS.
- **Persistent self-signed macOS code signing**, following Oriel's approach: release builds
  reuse the same certificate, sign the app and installer, and verify signatures before uploading.
- **macOS automatic updates** with separate signed updater archives and manifest entries for
  Apple Silicon and Intel.

### Fixed

- macOS bundles include standalone, checksum-verified FFmpeg builds with the H.264 encoder,
  title rendering, and subtitle filters needed for preview rendering and playback proxies.
- Mac language-model helpers avoid a dependency on Homebrew's OpenMP runtime, and CPU fallback
  builds do not inherit the CI runner's CPU instruction set.
- CI validates both Mac architectures, required sidecar features, and system-library-only
  dependencies before packaging. Temporary signing keychains are cleaned up even on failure.

### Installation notes

- Open the DMG and drag **GhostReel** into **Applications**. Builds are self-signed and are not
  notarized by Apple; after the first launch is blocked, approve the app in **System Settings →
  Privacy & Security → Open Anyway**.
- Existing Linux and Windows installers continue to use CUDA; macOS uses Metal with CPU fallback.

## [0.7.1] — 2026-09-29

### Fixed

- **Windows**: a discovery file left behind by a GhostPen that was killed (for example at logoff)
  no longer costs every run a 2-second wait on its dead port: GhostReel checks GhostPen's process
  first, as it already did on Linux and macOS.

## [0.7.0] — 2026-09-28

### Added

- **GhostPen's shared models**: when GhostPen is running, GhostReel uses its model service
  (transcription, vision, chat with tools, embeddings) instead of loading a second copy of the models
  into GPU memory. Backends set to `auto` pick it up from GhostPen's discovery file; without GhostPen,
  GhostReel runs its own models as before. `[ai] use_ghost_service = false` (or
  `GHOSTREEL_NO_GHOST_SERVICE`) turns it off, and `ghostreel doctor` shows what the service offers.
- Requests to a server ask for the configured context size (`options.num_ctx`), and an indexing run
  tells GhostPen to free its models when it ends.

### Changed

- **Faster releases**: the CUDA helpers and the Rust build cache are saved from `master`, where
  every release can reuse them, instead of under each release tag, where the next one couldn't.

## [0.6.0] — 2026-09-23

### Added

- **B-roll only script chats**: a composer switch that cuts a montage on a theme with no interviews
  and no voice-over. Each chat keeps its choice, and chooses between the clips' natural sound or
  silence (for music). The model gets its own editing instructions (theme, shot-size progression,
  visual continuity), the footage digest marks interview tapes, and any clip over someone speaking
  on the microphone is dropped.
- **Full model log**: a "Full log" button in the script chat shows every prompt, the model's
  thinking, its answers with token counts and timing, and the local helper's output, live while a
  turn runs. llama.cpp debug noise is filtered out.

### Fixed

- **Claude CLI backend**: the prompt is sent on stdin as a plain brief. Pointed at a prompt file,
  Claude described the file instead of answering ("no JSON object in CLI output").
- **Claude CLI sessions**: turns resume their own pinned session instead of `--continue`, which
  could pick up whatever Claude session last ran in the folder.

## [0.5.0] — 2026-09-22

### Added

- **Built-in Web Server (Remote Access)**: GhostReel can now serve its full React desktop UI over HTTP,
  allowing users to view projects, monitor tasks, and drive editing from a phone, tablet, or another
  computer on the local network.
- **Embedded Axum web server (`webui.rs`)**: Reads the embedded frontend bundle from Tauri's assets,
  serves media clips and keyframe thumbnails, and proxies desktop invocations via `POST /api/call`.
- **Real-time Server-Sent Events (`/api/events`)**: Streams live queue events, background task updates,
  and chat generation progress to all connected web clients via `onEvent()`.
- **Optional HTTP Basic Authentication**: Protect web access with configurable username and password credentials.
- **Web Access Settings**: Dedicated configuration section in Settings to toggle the server, customize bind
  address/port, set credentials, and view active LAN URLs.

## [0.4.5] — 2026-09-22

### Added

- **Configurable pipeline stages per project**: Projects now store pipeline stage configuration
  (`probe`, `transcribe`, `frames`, `describe`, `embed`) persisted in SQLite (`projects.pipeline_json`,
  migration 11).
- **Index without transcription (b-roll / dialogue-free footage)**: Speech transcription can now be
  disabled during project creation or dynamically toggled later. Disabled stages are skipped entirely
  during index runs and excluded from progress estimation.
- **Smart pipeline job synchronization**: When a stage is disabled across all projects watching a video,
  pending and queued jobs are marked `skipped`. Re-enabling a stage automatically restores them to `pending`
  for the next index run (while respecting zero-audio videos).
- **CLI pipeline management**:
  - `ghostreel project create <name> --no-transcribe` or `--stages <list>`
  - `ghostreel project config -p <project> [--enable|--disable|--no-transcribe|--transcribe]`
  - `ghostreel project show -p <project>` displays active and disabled stages
  - `ghostreel index -p <project> [--stages|--skip|--no-transcribe]`
- **Desktop UI pipeline controls**: Added a checkbox in the project creation modal to toggle
  transcription, and a dedicated **Pipeline Stages** section inside the `[ ⚙ Project ▾ ]` header dropdown
  to toggle stages interactively with clean vertical alignment.

## [0.4.4] — 2026-09-22

### Added

- **Concurrent multi-sequence batching in `ghostreel-llm`**: Added `--concurrency <N>` to the
  standalone llama.cpp helper, evaluating visual prompts and autoregressively decoding tokens for
  multiple keyframes concurrently in continuous forward passes. Automatically computes optimal
  concurrency based on free GPU VRAM and model weights (e.g. 4 concurrent sequences on 12 GB VRAM),
  increasing describe throughput by up to ~6× (~0.75s/frame vs ~4.5s/frame).
- **Configurable keyframe vision sampling resolution**: Default sampling resolution resized from
  1280px to 768px (configurable down to 512px / 640px or up to 1024px / 1280px). Cuts visual token
  counts and prompt evaluation time by ~2–4× while preserving sharp scene understanding. Available
  in AI Models settings and directly in the project view.
- **Lazy camera steadiness analysis**: Decoupled ffmpeg shake and jerk measurement from synchronous
  keyframe extraction so initial indexing completes much faster. Steadiness runs as a dedicated
  background job post-indexing or on-demand, with support for re-analyzing existing projects.
- **Streamlined Project Header & Actions Menu**: Replaced crowded horizontal header buttons with a
  clean right-aligned `[ ⚙ Project ▾ ]` actions menu beside `[ Index now ]`. Consolidates sampling
  resolution, keyframe rebuilds, camera shake analysis, project renaming, and instant access to
  "Delete project…" without scrolling down the video table.

## [0.4.3] — 2026-09-22

### Fixed

- **Jev is reachable from any chat.** The **Model / Jev / Jev → model** selector disappeared as
  soon as a chat was selected, so building with Jev was only possible from a fresh chat. It is
  always shown now, and the chosen mode no longer resets when switching or starting chats.
- **A build continues the chat it was asked in.** Building with Jev inside an open chat adds the
  brief, the cut and its editorial notes to that session instead of opening a new one, so the
  model's next turn still has the whole conversation.
- **Chats and timelines stay in step.** A new chat starts with an empty timeline instead of showing
  the last script of another chat; opening a script selects the chat it belongs to; the chat link
  to the version on screen is marked; and saving an edited script keeps it in its session.
- **Existing preview renders are found.** The preview panel picks up an MP4 already rendered for
  the script, and the preview/export task still running or finished for it, after navigating away
  and back.

## [0.4.2] — 2026-09-21

### Added

- **Switch chat brain directly in the composer.** A dedicated brain bar in the script chat composer
  allows switching between **Auto**, **Local** (this computer), **Server**, and **CLI** without
  navigating to Settings or Models. Depending on the selected backend, it exposes the local model
  picker and think toggle, CLI tool and model selector with availability check, or server endpoint
  configuration directly within the chat workflow.
- **Image and screenshot attachments in script chat.** Paste screenshots directly from the clipboard,
  drag and drop images, or pick files into the composer. Thumbnails can be previewed in a lightbox modal
  and removed before drafting.

### Fixed

- **Chat progress and tool execution chips are preserved across navigation.** Navigating away from
  the chat panel (e.g. to Activity, Models, or Settings) during a live turn no longer loses the
  running state or tool chips. The session cache and task queue synchronize live progress, keep the
  composer locked during execution, and automatically reload messages and scripts upon completion.
- **Immediate session update on turn start.** Chat sessions update their timestamp and order
  immediately when a new prompt is sent, ensuring active sessions remain prioritized in the sidebar.
- **File export save dialog allowed by ACL.** Added missing `dialog:allow-save` permission to Tauri
  capabilities, resolving `Command plugin:dialog|save not allowed by ACL` when exporting MP4,
  Premiere (FCP XML), or OpenTimelineIO (.otio).

## [0.4.1] — 2026-09-21

### Changed

- **The script composer is one decision.** The chat box used to share a row with a Send button, a
  "Jev drafts first" checkbox and a "Build with Jev" button, which left the input about 130 px wide
  in the narrow chat column with its placeholder clipped mid-word. The textarea now takes the full
  width; beneath it a three-way control — **Model**, **Jev**, **Jev → model** — picks how the brief
  becomes a cut, with one action button whose label follows it and a one-line hint saying what each
  costs. The Jev modes are disabled with a reason when no key is set, instead of failing after
  being chosen.

### Added

- **The editorial judge can be switched off on its own** (`jev.judge`, and a pill in the composer).
  `jev.enabled` is still the master switch — off means nothing leaves the machine — but it also
  gates building with Jev, so turning the judge off used to take the Jev modes with it. Defaults
  on; existing config files are unaffected.

## [0.4.0] — 2026-09-21

### Added

- **Refining, as something that repeats and keeps the best.** `ghostreel script refine -p P
  --session N --rounds 3` asks the chat brain to improve a cut several times and keeps the best
  round the judge saw, never the last — a round can make a cut worse, and one did. On the Greet
  Mag brief: Jev's build at 61, then 66 / 67 / 63 across three rounds, with flow going 0.57 → 0.93
  and the ending 0.49 → 0.84. With Jev off there is no fitness to climb, so it degrades to plain
  repeated turns.
- **"Jev drafts first" in the app.** A toggle beside the chat box turns Send into the whole chain:
  Jev chooses a cut out of the index, the judge reads it, and whichever brain Settings names
  refines it from there. This is what makes the chain worth having for a local model — writing
  from scratch the local Qwen scored 38 mechanically and 56 editorially; handed a built cut it
  scored 98 and 64, the same structural lift agy gives, because it is no longer doing the research
  it is bad at.
- **The cut closes on a picture rather than a talking head.** `hold_the_last_picture` used to
  extend whatever clip was last, which on a speaker gave two seconds of somebody moving their
  hands with the sound already finished. It now cuts away to a described shot with nobody talking
  in it, chosen by what it shares with the closing line. Only under a bed: without one the closing
  voice is that picture's own audio.

### Fixed

- **The interviewer pass was asking Jev the wrong way, twice.** Accuracy falls off with the length
  of the state rather than the number of questions — an unmistakable interviewer line reads 0.56
  against 63 lines and 0.96 against 20 — and `serde_json::Map` is a `BTreeMap`, so the framing key
  `what_this_is` sorted *after* `lines` and twenty lines of dialogue arrived before the sentence
  explaining what they were. That cost four of fourteen subject lines to false positives on a
  labelled set: the speaker's own words scoring 0.89 as the interviewer, 0.46 with the framing
  first. Windows are 20 lines now and the key is named to sort first, with a test that says so.
  `GHOSTREEL_DEBUG_JEV` dumps each request.
- **A beat ran on into the reply over the top.** One ended three segments past the speaker's last
  line, through "Yeah." "Yeah." into the interviewer starting a story of his own — ten words of
  ordinary English that no word count reaches and Jev scores 0.20. `end_on_turns` reads a run of
  two acknowledgements as a handover and keeps the longer side, so a pause inside somebody's own
  answer is left alone.
- **Refining barely changed anything, because it was barely told anything.** `judge::notes` only
  spoke below 0.4, so a cut scoring ending 0.49, opening 0.56 and brief 0.68 heard about none of
  them and changed only the one beat it was told about. The judge now always names the two
  dimensions losing the most points, ranked by points lost rather than by score.
- **Every refine turn was judged against the wrong text.** The turn passed its own message as the
  brief, so "says what was asked" scored the cut against "Improve this cut…" rather than against
  what was asked for. The same script read 67 in the turn and 76 against the real brief, four
  times running. It reads the session's first message now.
- **"Build with Jev" in the app was a dead end.** It saved the cut with no session and never
  judged it, so `save_as_session` had one caller in the repo — the CLI — and the built script was
  filed under the panel's orphans rather than under the conversation about to refine it.
- **`script import` had drifted from the repair sequence** it is meant to mirror, missing
  `clamp_beds_to_beats` entirely.

## [0.3.2] — 2026-09-21

### Fixed

- **A clip could play five seconds of "Thank you."** A cut came back at 39.9 s against a 40 s
  target — a perfect duration score — with three of its eight clips being acknowledgements, a
  third of the piece. Every existing check passed it: the clips were long enough, they ended on
  sentences, the footage was real. Nothing asked whether the words were worth hearing.
  `empty_speech_issues` now reports a source-audio clip whose speech is under four words, and the
  prompt's checklist says it before the model drafts. Reported rather than dropped, because
  somebody thanking a neighbour may be the moment and only the model knows; clips under a bed are
  exempt, since nobody hears them.
- **A CLI brain was killed mid-script after 180 seconds.** One `CliAgentConfig` serves two jobs
  with very different clocks — describing a frame takes seconds, writing a script takes minutes,
  and agy needs about nine of them on a 96-video project. The chat now takes the larger of the
  agent's own timeout and `script.server_timeout_s`, which exists on the server path for exactly
  this reason. A longer setting is the operator's and is kept.


## [0.3.1] — 2026-09-21

### Fixed

- **A CLI agent could not run at all on Windows.** `CreateProcess` caps a command line at 32767
  characters and fails with os error 206, "The filename or extension is too long" — a message that
  names the binary rather than the argument that is actually too big. The script chat passes the
  whole project's speech in its prompt, 75 KB on a 96-video project, so every turn failed before
  the agent started. A prompt past the platform's limit is now written to a file and the agent is
  pointed at it; `claude` is granted `Read` and `agy` the directory. Unix allows megabytes, so the
  threshold is set high enough there that nothing spills and the path behaves exactly as it did.


## [0.3.0] — 2026-09-20

The release where a cut stopped being judged only by counting, and where standalone learned to
draft again. Measured on the same 40-second brief over 96 videos throughout: **agy 98/100
mechanically and 76/100 editorially, with no beat where the picture ignores the voice** — the
first cut all project to manage that.

### Added

- **An editorial judge** (`chat/judge.rs`, `jev.rs`). The score GhostReel keeps counts craft
  faults, and every one has a pass that drives it to zero. None of it reaches whether the shot on
  screen shows what the voice is talking about, whether the opening earns attention, or whether
  the ending lands — the three complaints that actually came back from watching previews. Jev
  answers those as probabilities in one request; the weights live in code. Off unless `jev.enabled`
  and a key are both set: it is the only part of GhostReel that leaves the machine. What it finds
  rides back to the model on the assistant message, because no repair pass can make a shot of a
  road illustrate a sentence about a dog. `ghostreel script judge <id>`.
- **Building a cut by choosing, with nothing generating anything** (`chat/build.rs`,
  `ghostreel script build`, *Build with Jev*). Code enumerates every quotable sentence and every
  described shot; Jev picks; code assembles. An invented timecode is not a bug that got fixed, it
  is a thing that cannot be expressed. 40.7 s against a 40 s target in **14 seconds**, against
  minutes for a model that writes.
- **Finding the interviewer by what they say** (`interviewer.rs`). `off_mic` was acoustic only, so
  an interviewer sitting near the mic read as the subject and a finished cut opened with "Okay,
  cool. So just tell me your name and the line of business that you're in." One Noul per line
  instead, batched per video. It also catches slates, mic checks and countdowns. Records how each
  flag was set (`off_mic_source`, `off_mic_p`, schema v9) so it can be reviewed, re-judged or
  undone — `--dry-run` and `--undo`.
- **Keyframes sampled where the picture changes** (`frames.change_budget`). A moving camera never
  trips a cut threshold, so a drive through a neighbourhood was sampled by the interval clock
  alone: every keyframe a different street, everything between them unindexed. The scores below
  the threshold were already being read and thrown away; accumulating them is the cumulative half
  of the twin-comparison algorithm (Zhang, Kankanhalli & Smoliar, 1993), at no extra decode.
- **Describing several frames at once** (`vision.describe_concurrency`). Generating a token means
  reading every weight out of VRAM, so the GPU spends decode waiting on memory; a batch reads them
  once. Measured 2.9× in isolation, 1.75× over a real re-index — 32 minutes to 18.
- **Server capability probing** (`Probe::caps`). GhostReel talks to anything OpenAI-compatible but
  only llama.cpp describes its own shape. Slots, per-slot context and router mode are detected, and
  the settings page offers a control only when the server can honour it. `doctor` now warns when
  the chat's context exceeds what a slot actually has.
- **Script metrics and a replay eval** (`chat/metrics.rs`, `tests/eval_replay.rs`). Four recorded
  drafts replayed against the footage they refer to, so a change to the repair passes is measured
  rather than discovered in a preview weeks later.
- **Rich tool descriptions** (`chat/tools.rs`) and a **tool memo**, so a model that asks the same
  question twice gets the answer back with a note instead of running it again.
- **A model catalog entry for `qwen3.5-9b`** — the only local model here that can write a script.

### Changed

- **Standalone drafts again.** A local model is grammar-constrained to one action per round and
  `reply` is the cheapest branch; two different models declined a project outright. Four things
  were wrong, each hiding the next: the prompt described every word anybody said and nothing about
  what is on screen (`picture_digest`), a reply before any tool call ended the turn, `ToolMemo` was
  not wired into this path so the same question was asked forever, and the final call still offered
  `reply` — one run did the whole job then handed it over as markdown prose.
- **A cut made of speech is fitted by losing a beat, not by cutting a sentence.** Speech is never
  scaled, so such a cut could not be fitted at all: 179.6 s against a 40 s target produced a
  warning and nothing else. Whole beats go instead, planned up front and never below half the clips
  the model chose. A recorded draft replays at 81 rather than 55.
- **The length is spelled out as arithmetic.** "40 seconds" and "a clip may run to 30 s" is a
  contradiction a model resolves by ignoring the first.
- **The last word finishes**, even when the transcript says it already has: Whisper quantises
  timestamps, so a cut exactly on a boundary takes the word's tail.
- **Pictures give way to the voice**, so b-roll is no longer a pause between interviews, and the
  piece **holds its last picture** for two seconds of quiet instead of stopping on a word.
- **`--redo describe` actually redoes it.** It reset the job rows and left the descriptions, so the
  stage found nothing to do and reported "96 jobs ok" in eighteen seconds.
- **A run of failures is a broken backend, not bad frames.** Storing each error as a frame's
  description turned 576 good descriptions into errors that read as finished work.
- **`GHOSTREEL_DEBUG_CHAT` dumps every local round**, not only the final draft — which a turn
  ending in `reply` never reaches.

### Fixed

- **`pad_speech` padded muted clips**, holding b-roll until speech nobody can hear had finished: a
  two-second cutaway became twenty.
- **`clamp_beds_to_beats` cut speakers off.** It is the last thing to touch a bed; it now holds the
  beat's last shot for the seconds the voice needs.
- **A capped option pool was truncated, not spread.** Jev saw shots from 25 of 96 videos, and
  re-indexing made it worse.
- **Narration is a voice.** A beat carried by a written line was described to the judge as playing
  silent, and the advice that came back was about a quote that did not exist.


### Added
- **`scripts/install-local.sh`** — build from source and install for the current user, the way
  GhostPen does it: `ghostreel-app` and `ghostreel` into `~/.local/bin` with a desktop entry and
  icon, `--helpers` to add the local model helpers, `--no-build` to install what is already there.
  It builds through `tauri build`, since a bare `cargo build` leaves the app pointing at the Vite
  dev server and opening on a blank window.

### Fixed
- **A bed could still stop in the middle of a sentence.** The guarantee that a cut never leaves
  someone half-spoken covered clips only, and a bed is where most of the speech lives once one is
  laid — three of four beds in a Bonsai 2 cut and one in agy's ended mid-thought. A bed is now
  pulled onto whole sentences like any clip, within the pictures it plays under, so the clamp that
  keeps it inside its beat cannot undo the fix.
- **A redraft that came back worse used to win.** When the checks found a problem the model gets
  one more attempt, and whatever it returned was accepted — so a model that answered the complaint
  by breaking something else quietly replaced a better draft. The redraft is now kept only when it
  scores at least as well by the same measure the score command uses, and the turn says when it
  threw one away.
- **A chat no longer looks empty if you leave it mid-turn.** Everything a turn produced — the
  question, the tools it ran, the reply — was written to the database only when the turn finished,
  so the message you had just sent lived solely in the panel's own state: navigate away and back
  while it worked, and the conversation was blank although Activity still showed the task. Closing
  the app mid-turn lost the question entirely. What was asked is now recorded before the work
  starts.
- **The chat progress bar never moved.** The task reported its note but never its progress, so the
  bar sat at zero for the whole turn. Researching is now counted against the round budget, and
  drafting — where nothing can be counted until the model stops — shows a travelling stripe and
  says what it is doing, instead of a percentage that would be a guess.
- **Renaming the checkout no longer breaks the build in a way nobody can read.** Cargo records
  absolute paths in build-script output and never notices the directory moved, so tauri-build read
  its plugin permissions from the old location and failed with a path naming a repository that no
  longer exists (`.../Code/HighVid/target/...`). The app's build script now stops with what
  actually happened and what to run, `scripts/clean-stale-target.sh` removes exactly the build
  directories whose recorded paths have stopped existing — 54 of them here — and the installer
  runs it first. A path that points elsewhere but still exists is left alone: that is a shared
  `CARGO_TARGET_DIR`, not a stale cache.

## [0.2.0] — 2026-09-19

The script chat stopped being a lottery. Every word spoken in the project goes to the editor before
it cuts, a voice can run on under the pictures instead of stopping at the cutaway, no clip ever ends
in the middle of a sentence, and the timeline is edited by ear rather than by dragging. Timeline
export is written here now, so nothing Python ships in the bundle.

Interviews survive the cut in particular: sentences are never scaled to hit a length, clips no
longer stop on the last sample of a word, every join is faded, and the editor can answer in words
instead of always redrafting.

### Added
- **A voice can run under the pictures.** Sound was bound to whatever clip was on screen — one
  `audio` field per clip, `source` or `mute` — so the moment a beat cut away from a speaker it
  fell silent, and every teaser came out as a talking head followed by a mute postcard. A beat can
  now carry a *bed*: the stretch of speech that plays across it while the pictures change
  underneath. The editing rules asked for exactly this ("cut to a picture of what they are
  describing while they keep talking"); the schema had no way to say it.

  The pipeline lays beds itself where a beat would otherwise go quiet, so it works with a local
  model that knows nothing about the field, and the editor can name one explicitly. A laid bed
  starts as far before the speaker's own clip as that clip sits into the beat, so their lips still
  match when we cut to them, and it stops at a sentence end before the interviewer's next question
  (`script.infer_audio_beds`, `script.max_bed_extend_s`). On the reference footage the b-roll went
  from digital silence to her voice at a normal level.

  Exports carry it as a real J-cut: A1 holds one audio clip spanning several video clips, which is
  what an editor would cut by hand in Premiere.
- **The script editor shows the cut on three lanes** — titles, picture and sound — the way an NLE
  does, because a bed is invisible in a list of beats. A striped bar is a voice the pipeline
  carried under the pictures.

  It is edited by keyboard as much as by mouse, because the decisions here are fractions of a
  second and a drag cannot hit them: the preview player's playhead is drawn across the lanes,
  clicking seeks, `←`/`→` trim the out point (`shift` the in point) by a second, `alt` by 0.2 s and
  `ctrl` by 5 s, `i`/`o` put an edge exactly where you are listening, `s` pulls both edges onto the
  nearest sentence, and `z` zooms to the selected beat. The keys are listed under the lanes.
- **The editor can reply.** A third action carries text and drafts nothing, so a question, an
  ambiguous brief or a message that is not about the video gets an answer instead of a script. A
  note pasted into the chat by mistake used to come back as a 120 s single-beat draft. A reply
  leaves the previous version alone.
- **The audio track with the speech.** A field recording carries several tracks — on this project
  four, two of them digital silence — and the preview took the first on faith. The index records
  the loudest non-silent one and previews use it.
- **Off-microphone speech, marked.** In an interview the subject is on a lav and the questions come
  from across the room, 12 dB down. Each transcript segment is compared with the video's median
  speech level and flagged; the rules say never to open a clip or build a beat on one.
- **Even out audio** — a checkbox beside Burn titles that levels loudness across clips
  (`loudnorm`), for cuts that mix a lav with a room mic.
- **Task cards open**, showing what the turn is working on and a live log of each tool call.
- **Timeline export works again, and carries nothing with it.** Export failed with "ghostreel-otio
  sidecar not found": staging and packaging both knew about the OpenTimelineIO sidecar, but nothing
  ever built it, so every release shipped without it. Rather than freeze 11.9 MB of Python into
  each bundle, Final Cut Pro 7 XML is now written here (`fcpxml.rs`) — frame counts on the right
  clock, NTSC rates, gaps as positions, files declared once and referenced by id — and read back
  for validation. `.otio` was always written in Rust; both formats now are, and the sidecar,
  its build script, its CI steps and the Python toolchain are gone.

  On the reference footage the Rust writer's XML is byte for byte what the official
  `otio-fcp-adapter` produced, save one filename it left percent-encoded, and OpenTimelineIO reads
  the two files back identically. A fixture from that adapter is checked in and compared byte for
  byte on every test run.


- **Every word spoken is in front of the editor before it cuts.** A model that had to *ask* for
  each transcript only read the tapes it already suspected: one run opened two videos, built the
  whole teaser out of the speaker it found there, and never looked at the three other people who
  said better things. The project's speech now goes in the prompt up front — with the timestamps to
  cut on and the interviewer's questions marked — which is the order an editor works in: read the
  interviews, decide the story, then go looking for pictures. It costs about 11 500 tokens for a
  96-video project. Qwen3.5-9B went from 113–135 % over its target across four runs to 20 %, and
  Bonsai-27B, which had never produced a usable script, found five different residents.
  (`script.speech_in_prompt`; a local model gets half its window, and tapes that do not fit are
  named rather than hidden.)
- **The editor is told how to work here**, not only what a good cut is: a short method at the top
  of the prompt — read the transcripts, find a picture for each chosen sentence, show the face then
  cut away with a bed, fix the total yourself — and a checklist to run before answering.
- **The repairs are fed back to the model.** The repair pass runs after the last redraft, so
  nothing ever told the editor what had been changed for it; it made the same edit next turn and
  the pipeline undid it again. What was applied now rides on the assistant message every backend
  replays, and a rule says what it means: already done, build on it.

### Changed
- **Length is a target, not a quota.** Speech clips are never scaled; pictures are the only thing
  trimmed or held. A 40 s ask now lands at 43.9 s with every sentence whole.
- **The interview/b-roll balance is the editor's decision**, not a hidden 70 % cap
  (`script.speech_budget` defaults to 1.0 and is a house rule when lowered).
- **CLI agent brains continue their own conversation.** Every tool round re-sent the whole
  transcript as a fresh invocation, so each round cost more than the last — on a 96-video library
  agy spent over three minutes on round one and hit the timeout. Now only the new tool result is
  sent (`claude`/`agy --continue`, `codex exec resume --last`; opencode has no equivalent).
  `claude` and `codex` also skip permission prompts, as agy already did: a prompt nobody can answer
  hangs the turn until it times out.
- The rules ask for one story rather than a list of moments, for a speaker's face to be seen before
  cutting to what they describe, and for no small talk unless it is asked for.

### Fixed
- **A cut never stops in the middle of a sentence.** The fit that runs last can trim a speech clip
  by seconds, and the only repair after it reached 0.75 s — so clips ended 0.27 s to 2.65 s before
  the speaker finished, one of them mid-word, four of four in a single run. Every clip carrying a
  voice is now put back on a whole sentence after fitting: out to the end of the sentence when that
  is within `script.max_speech_extend_s`, back to where the previous one ended when it is further.
  The length gives way to the speaker.
- **A long search no longer kills the turn.** Every round re-sends the whole conversation, so a
  model that kept looking eventually could not fit another one: 199 tool calls, then a raw
  "exceeds the available context size" from the server with nothing drafted and twenty minutes of
  research thrown away. Three quarters of the window is kept for the conversation, the oldest tool
  results are forgotten to make room, and when there is nothing left to forget the loop stops
  looking and writes the script.
- **A model that would not stop generating hung the turn.** Server requests had no `max_tokens` and
  a 300 s ceiling, so 11 347 tokens of one draft ran until the socket timed out and the turn died
  as "error sending request". Both are now generous and configurable
  (`script.max_answer_tokens` 16384, `script.server_timeout_s` 1800): the cap exists so a runaway
  fails as itself, not to ration a long script from a slow model.
- **A bed could outlive the beat it played under.** Beds are laid before the cut is fitted, and
  fitting trims the pictures — one came back 19.9 s long under an 11.9 s beat, playing over the
  next beat and stacking two clips on A1 in the export.
- **A beat id is a handle, not a sentence.** The preview groups clips by it and titles are keyed on
  it, but one model pasted a whole transcript quote into it and another left every one empty. An
  unusable id is replaced with a slug of the beat's purpose, and duplicates are numbered.
- `config set` accepts `max_tool_rounds`, which had a field and documentation but no key — the
  research budget could only be changed by editing the file by hand.
- **Sentences cut mid-word.** Three interview clips in a row ended inside a word: the fitting pass
  scaled speech after it had been snapped to sentences, so the number won (203.92 instead of
  204.68, 75.55 instead of 77.00, 155.86 instead of 156.78).
- **The last word chopped.** Whisper's segments are contiguous in continuous speech, so the guard
  against running into the next sentence collapsed to the current segment's end and the clip
  stopped on the final sample. A clip may now run a little past the last word
  (`script.speech_overrun_s`, 0.35 s), and every clip is faded in and out at its join
  (`script.audio_fade_s`, 120 ms).
- **A word from the next sentence, audible.** That overrun reached into what came next, so a clip
  ending on "community" came out as "community and". The fade now starts at the last sentence end
  inside the clip: the decay survives, the next word is already at zero.
- **Stop did nothing to a script chat.** It set a flag only the index loop read between items, and
  a chat turn is one long item. The turn now checks between tool rounds and before each model
  call, and the local backend kills the helper process, where the generation actually runs. A
  stopped turn reports as cancelled, not failed.
- **Changing the audio settings appeared to do nothing** — proxies carry encoded audio, so a clip
  kept whatever levelling and fade it was first built with. They are keyed on it now.
- **The chat scrolled the whole application**; it scrolls itself.
- Tool rounds get the draft's token budget; at the old 2048 default a model that reasons first ran
  out mid-round and took the turn with it.
- A chat session can be removed from the Scripts panel (its scripts are kept).

## [0.1.7] — 2026-09-18

### Fixed
- **An interview-led cut came in at 70 % of its target.** Speech was held to a fixed share of the
  length (70 %) to leave room for the pictures — but a teaser built from what people say has no
  pictures to fill the rest, so a 60 s target produced 41.6 s, exactly the share. Speech now gives
  way only as far as the pictures actually present can cover; the same prompt and footage now
  lands at 60.7 s. The share was also hardcoded rather than read from `script.speech_budget`.

## [0.1.6] — 2026-09-18

The standalone script chat went from producing empty, silent scripts to complete, narrated,
interview-led cuts that land on the target length; the index now measures how steady the camera
is and the editor cuts around the shaky stretches; camera originals play in the app through a proxy.

### Added
- **Camera steadiness, measured at index time.** Each video is analysed from its own pictures — a
  patch grid with contrast selection, a robust similarity fit (translation, rotation, scale) with
  a median consensus so a person moving in the shot is not mistaken for the camera, and the camera
  path split by frequency at 30 fps. Two quantities per 4 s window: *tremor* (fast movement the
  hand adds) and *sway* (movement within a second that is undone — the slow back-and-forth of an
  unstabilised walking shot). Decoding runs on the GPU when it can (8× faster), CPU otherwise.
  Validated against ffmpeg's vid.stab on eleven clips (agreement within ~0.1) and against the
  editor's own eye on four labelled stretches.
- **Camera style per clip** — `static`, `tripod`, `stabilised` or `handheld` — read from the
  tremor floor and how much the camera moves on purpose. Shown in the Library's new **Camera**
  column and reported to the script editor by `list_videos`, `search_moments` and `get_video`.
- **Shaky stretches as timestamps**, not a verdict on the file: `get_video` lists `shaky_at`
  ranges, search hits carry a `shaky` flag, and the video panel draws a clickable shake bar under
  the player. A stretch is shaky when tremor or sway is over its line, and — for handheld footage
  — when it is twice the clip's own ordinary level, so a handheld clip keeps its usual stretches
  and loses only the worse ones.
- **The script editor never cuts from a shaky stretch.** A clip that lands on one is moved to the
  nearest steady stretch of the same shot, or dropped with the reason when the shot has none.
- **Thinking, configurable per capability.** The local model can reason before it answers; the
  grammar that constrains its JSON now binds only after `</think>`, and the thought is capped at
  half the output budget so it cannot starve the answer. On for script drafts, off for per-keyframe
  descriptions; `vision.think` / `chat_model.think` in config, CLI and the Models page.
- **`[script]` settings** — every number the script generator uses (clip lengths, target
  tolerances, narration pace, research budget, shake limits), settable with `ghostreel config set`
  and over MCP.
- **MCP**: `get_settings`, `set_settings` (same keys as the CLI) and `preview_script`, so a remote
  GhostReel can be configured, driven and checked from another machine.
- **codex** as a fourth coding-agent CLI backend (`codex exec --json`, images attached with `-i`).
- **Remove a chat session** from the Scripts panel (its scripts are kept).
- **Playback proxy** for camera originals: a 4K 10-bit 4:2:2 file sat black in the player for a
  long time; the app now builds a 720p copy on first open (NVENC when available) and keeps it.
  Keyframes, previews and exports still use the original.
- Rule 6a for the editor: when people talk on camera, build the story from what they say — cut to
  whole sentences on their own audio; voice-over is for the scenery between.

### Changed
- **Research budget**: a server or coding-agent CLI brain gets 60 tool rounds and full-size tool
  results (it was 8 rounds and 1500 characters, sized for a small local model); a local model gets
  10. `chat_model.max_tool_rounds` overrides either.
- **Grounding**: a clip the model never opened is no longer thrown away. If the range is inside the
  video and has indexed keyframes or speech, it is kept and reported as checked; only ranges with
  nothing indexed are dropped. With enough unopened picks a whole script used to collapse to
  "unable to assemble a script".
- **Fitting to target** is one pass that measures once: pictures give way first, speech only if
  that is not enough, and pictures are held longer (never past the voice-over) when the cut is
  short. The final pass before saving works to 2 % of the target. Three independent cutters used to
  compound, and a cut at 58.6 s once came out at 29.5 s.
- **Speech-aware audio**: `get_video` and `list_videos` report whether anyone speaks; a clip with
  no transcript in range cannot carry source audio, and a beat playing someone's own audio cannot
  also carry narration. The editor is told to prefer a mounted or stabilised take when two clips
  cover the same moment.
- The draft prompt lists the footage the model is allowed to cut; it is asked to come in ~10 %
  long, since trimming is safe and growing is not.
- Beats left silent get their narration written one at a time: a small model does that reliably,
  and reliably leaves `narration` empty when it is one field of a nested draft.
- Tool result and round limits, and every other pipeline constant, moved to `[script]`.

### Fixed
- **Models page: "CLI agent" could not be selected** — the desktop app rejected `backend = "cli"`
  outright, so the control snapped back. Selecting it also fills in the default tool; the picker
  used to show `claude` while the config held an empty string.
- **CLI agents looked "not installed" in the app.** A desktop launch inherits the session's PATH
  (`/usr/local/bin:/usr/bin`), not the shell's; `claude`, `agy`, `opencode` and `codex` in
  `~/.local/bin` or `~/.bun/bin` are now found.
- **Standalone script chat lost its draft to a 2048-token cap.** Every local completion asked for
  at most 2048 tokens; a real script runs past that, the helper stopped mid-object, and the one
  place that swallowed the parse error reported "unable to assemble a script" with no reason. The
  draft now gets a budget out of the configured context, and a cut-off answer is an error that says
  so.
- **Silent scripts.** `get_video` never said whether anyone speaks, so the model marked scenery
  `source` and then obeyed the rule that silences narration where people talk. Interviews were
  invisible in `list_videos`, so talking heads were cut as b-roll and muted mid-sentence under a
  voice-over.
- `codex` treats a non-TTY stdin as extra prompt input and hangs; every CLI tool now runs with stdin
  closed.
- Tests: fake CLI scripts used `echo` with `\n`, which dash (Ubuntu's `/bin/sh`) expands; CI failed
  while the Arch dev box passed. They use `printf` now.
- Repo references point at `highercomve/GhostReel` after the transfer; the updater endpoint follows
  the redirect either way.

### Notes for the standalone profile
- Measured on the reference footage (96 clips, 88.7 GB): a full index peaks at 6.5 GB of VRAM and a
  script turn at 6.8 GB with `chat_model.ctx_tokens = 16384`, `kv_cache = q4_0` — inside the 8 GB
  budget.
- A rebuilt `ghostreel-llm` must be built with `scripts/build-helpers.sh` (CUDA); a plain
  `cargo build` silently produces a CPU-only helper.
- Moving the repository leaves stale absolute paths in `target/`; clean `target/*/build/` for
  `tauri` and `llama-cpp-sys-2` after a move.

## [0.1.5] and earlier

See the git history: `git log v0.1.5`.

[Unreleased]: https://github.com/highercomve/GhostReel/compare/v0.14.0...HEAD
[0.15.0]: https://github.com/highercomve/GhostReel/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/highercomve/GhostReel/compare/v0.13.2...v0.14.0
[0.13.2]: https://github.com/highercomve/GhostReel/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/highercomve/GhostReel/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/highercomve/GhostReel/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/highercomve/GhostReel/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/highercomve/GhostReel/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/highercomve/GhostReel/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/highercomve/GhostReel/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/highercomve/GhostReel/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/highercomve/GhostReel/compare/v0.7.2...v0.8.0
[0.7.2]: https://github.com/highercomve/GhostReel/compare/v0.7.1...v0.7.2
[0.2.0]: https://github.com/highercomve/GhostReel/compare/v0.1.7...v0.2.0
[0.1.7]: https://github.com/highercomve/GhostReel/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/highercomve/GhostReel/compare/v0.1.5...v0.1.6
