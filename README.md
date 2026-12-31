# MyFileCabiNet

Private, local-first desktop RAG application (Tauri + React + FastAPI + local llama.cpp). Runs fully on-device with no cloud APIs and no telemetry.

## What it does
- Indexes multiple local folders (documents, spreadsheets, JSON, images, emails/archives where supported).
- Answers only from connected files, with grounded direct document citations and a split-pane source viewer.
- Includes a searchable Connected Files browser for opening sources directly; chat availability during background indexing follows the machine memory plan.
- Automatically selects Qwen models, quantization, context window, and memory layout for the detected hardware, and monitors memory pressure.

## Hardware/model catalog attribution
The local hardware and model sizing catalog is derived from the StudioTV LLM VRAM Calculator (https://studiotvai.com/llm-vram-calculator), licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Generated snapshot metadata records the attribution and source rules version. Regenerate the snapshot with `.\backend\.venv\Scripts\python -m backend.hardware.catalog_sync`.

## Prerequisites
- Windows 10/11 x64 (cross-platform code supports macOS/Linux development and future builds)
- Python 3.11+
- Node.js 20+
- Rust toolchain (for Tauri desktop build)
- Local llama-server binary (`llama-server.exe` on Windows, `llama-server` on Unix) + GGUF model files

## Backend dev
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd ..
.\backend\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

## Frontend dev
```powershell
npm install
npm run dev
```

## Desktop (Tauri) dev
```powershell
npm install
npm run tauri dev
```

The Tauri app starts the local backend sidecar in packaged builds and falls back to `python -m uvicorn backend.main:app` in dev if the sidecar is unavailable. On exit it kills the spawned backend process.

## Runtime config and dev test cases
Project-root `app_config.json` resolves settings by profile (`dev` / `build`) and OS (`windows` / `macos` / `linux`):

```json
{
  "os": {
    "windows": {},
    "macos": {},
    "linux": {}
  },
  "dev": {
    "force_onboarding_on_launch": true,
    "test_case_selection": true
  },
  "build": {
    "force_onboarding_on_launch": false,
    "test_case_selection": false
  }
}
```

- Precedence: built-in defaults -> `<profile>` -> `os.<os>` -> `<profile>.os.<os>`, plus env overrides `BRIEFCASE_FORCE_ONBOARDING` and `BRIEFCASE_TEST_CASE_SELECTION`.
- Active profile defaults to `dev` for source runs and `build` for packaged/frozen backends; `BRIEFCASE_PROFILE` overrides it. The Tauri shell passes the profile and `BRIEFCASE_CONFIG` path automatically.
- When `test_case_selection` is enabled, the chat composer shows a dev-only picker populated from `data/eval/*/test_cases.json`; selecting a case fills the composer with its question.
- Inspect the active resolved config at `GET /api/system/config`; test cases are served by `GET /api/dev/test-cases`.

## Tests / checks
```powershell
.\backend\.venv\Scripts\python -m pytest backend/tests -q
npm run build
```

`npm run build` requires frontend dependencies installed (`npm install`).

## Packaging notes (Windows/macOS/Linux)
- Build frontend + Tauri bundle: `npm run tauri build`
- Bundle a platform-specific backend executable as a Tauri sidecar named `myfilecabinet-backend` (PyInstaller/py2exe equivalent) and place it in `src-tauri/bin/` per Tauri sidecar naming conventions.
- Bundle llama-server binaries and optionally pre-staged GGUF models under an app-accessible local directory.
- Ensure the packaged app runs offline with no external API endpoints.
