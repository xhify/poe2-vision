# Capture Backend Integration Design

Date: 2026-04-10
Status: Approved for spec review
Target branch: `master`

## Goal

Integrate the full screenshot backend switching capability from `feature/dxcam-onnx-gui-enhance` into the current `master` branch without overwriting the newer `BotState` and GUI refactor that already exists in the working tree.

The delivered behavior must let the user:

- choose a preferred capture backend in settings: `dxcam` or `mss`
- persist that preference in settings
- start the bot with the preferred backend
- switch backend while the bot is running
- automatically fall back to `mss` when `dxcam` is unavailable or fails at runtime
- see the actual backend used at runtime in bot state and UI/log output

## Non-Goals

- no extraction of a new standalone capture module in this change
- no redesign of the rest of the bot state model
- no general screen capture abstraction beyond what is needed for `dxcam` and `mss`
- no end-to-end GUI automation test for real desktop capture

## Constraints

- `master` already contains significant uncommitted refactors in `gui.py`, `auto_follow.py`, and related files, so direct cherry-pick is unsafe
- implementation must preserve the current `BotState` / `BotConfig` integration pattern
- capture code must remain safe on Windows setups where `dxcam` is not installed or cannot initialize
- dependency declarations must stay aligned in both `pyproject.toml` and `environment.yml`

## Current State Summary

- `master` uses `mss` directly in `CaptureThread`
- current GUI code does not expose any screenshot backend control
- current settings defaults do not include `capture_backend`
- feature branch code proves the desired backend behavior exists, but it is implemented against an older GUI/bot interface and cannot be applied mechanically

## Proposed Design

### 1. Capture Backend Model

`FollowerBot` will track two values:

- `capture_backend`: the preferred backend requested by settings or the user
- `active_capture_backend`: the backend currently in use by the capture thread

Normalization rules:

- accepted values: `dxcam`, `mss`
- any other value normalizes to `dxcam`

Runtime rules:

- preferred `dxcam` should be attempted first
- if `dxcam` is missing or initialization fails, capture falls back to `mss`
- if `dxcam` fails during capture, the current run falls back to `mss`
- fallback updates `active_capture_backend` and emits a log message

### 2. CaptureThread Lifecycle Structure

`CaptureThread` will be reorganized internally into three responsibilities:

- backend configuration: store preferred backend and expose a safe runtime update path
- backend lifecycle: initialize and close `dxcam` / `mss` resources
- frame acquisition: retrieve a frame from whichever backend is currently active

The class will keep ownership of backend-specific objects such as the `dxcam` camera instance and `mss` handle. `FollowerBot` will not manipulate those objects directly.

### 3. Runtime Switching Semantics

When the bot is not running:

- changing the setting updates `capture_backend`
- no backend resources are created until bot start

When the bot is running:

- changing the setting updates `capture_backend`
- the running capture thread is asked to switch preferred backend safely
- the capture thread closes current resources and reinitializes using the new preference
- if the new preference is `dxcam` and initialization fails, it falls back to `mss`

The system will not attempt automatic oscillation back to `dxcam` after fallback during the same run. Returning to `dxcam` requires a new manual switch or a restart.

### 4. Settings Integration

`settings_manager.py` will add:

- default key `capture_backend: "dxcam"`

`settings.json` will be updated so the persisted sample/default file also contains `capture_backend`.

### 5. GUI Integration

`gui.py` will add a new settings control:

- label: `截图后端 (Capture Backend):`
- combobox values: `dxcam`, `mss`

GUI responsibilities:

- initialize the combobox from persisted settings
- apply the selected backend to `FollowerBot` during startup settings application
- propagate runtime user changes through a dedicated callback
- persist the new preferred backend immediately
- append a concise log message when the preferred backend changes

The GUI will continue to show the preferred value in the selector. Runtime status and logs will communicate the actual backend used.

### 6. Bot State / UI Status

`FollowerBot.get_state()` will continue to expose runtime state to the GUI and must include the active capture backend value already used by the right-side status text or log pipeline.

The intended user-facing distinction is:

- settings selector = preferred backend
- runtime status/log = active backend

### 7. Dependencies

Both dependency entry points will be updated:

- `pyproject.toml`: add `dxcam>=0.0.5`
- `environment.yml`: add `dxcam>=0.0.5` under pip dependencies

This keeps local `uv`/packaging installs and conda environment installs aligned.

## File-Level Change Plan

- `auto_follow.py`
  - add optional `dxcam` import
  - restructure `CaptureThread` to support dual backend lifecycle
  - add preferred/active backend state to `FollowerBot`
  - add `set_capture_backend()` and runtime synchronization
  - ensure bot state and logging reflect actual active backend
- `gui.py`
  - add capture backend label and combobox in the settings panel
  - apply persisted backend during startup
  - add backend change callback
  - surface backend change logs
- `settings_manager.py`
  - add `capture_backend` default
- `settings.json`
  - add persisted backend field
- `pyproject.toml`
  - add `dxcam`
- `environment.yml`
  - add `dxcam`

## Testing Strategy

Testing will avoid real desktop capture and focus on deterministic behavior.

Planned automated coverage:

- settings defaults include `capture_backend`
- backend normalization accepts `dxcam` and `mss` and coerces invalid input to `dxcam`
- capture thread chooses `mss` when `dxcam` is unavailable
- runtime switch updates preferred backend and active backend state correctly under fallback conditions

Planned non-automated verification:

- inspect GUI to confirm the backend selector is present and wired
- verify startup applies the persisted preferred backend
- verify log output reports fallback from `dxcam` to `mss`

## Risks And Mitigations

### Risk: current uncommitted GUI refactor diverges from feature branch

Mitigation:

- manually integrate only the capture backend behavior
- preserve the current `BotState` / callback API used in `master`

### Risk: `dxcam` runtime behavior differs across machines

Mitigation:

- keep import optional
- treat `dxcam` as opportunistic acceleration, not a hard dependency at runtime
- fall back to `mss` on initialization or capture failure

### Risk: state mismatch between preferred and active backend

Mitigation:

- keep separate fields for preferred and active values
- update active value only from capture lifecycle transitions
- surface active value to logs/UI for diagnosis

## Implementation Order

1. Add failing tests for settings defaults and backend normalization/fallback behavior.
2. Implement backend state and dual-backend capture lifecycle in `auto_follow.py`.
3. Wire settings persistence.
4. Add GUI selector and runtime callback.
5. Update dependency manifests.
6. Run targeted tests and static verification.

## Acceptance Criteria

- settings panel contains a `dxcam` / `mss` selector
- backend preference survives restart through settings persistence
- bot starts with the selected backend when possible
- if `dxcam` is unavailable or fails, capture continues via `mss` without crashing the bot
- runtime state/logging shows the actual backend being used
- current `master` GUI and bot refactor remain intact
