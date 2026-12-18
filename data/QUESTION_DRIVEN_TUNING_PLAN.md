# Question-Driven Model Tuning (Retiring the Workspace Setting)

## Decision

Remove the user-selected **Workspace** setting and tune each answer from the question itself. Domain detection is **LLM-assisted through the existing router classification call** (`IntentRouter.route`), with a deterministic keyword fallback when the model is unavailable, returns an invalid value, or omits the field.

## Reasoning

- The workspace preset was resolved globally, *before* routing, from either the chat request or the `app_settings.domain_profile` row. It was a single coarse bias applied to every question in every session regardless of topic.
- Thinking mode was already question-driven: the router derives `thinking_enabled` from intent (`MULTIHOP_REASONING`/`TABULAR_ANALYTICS` on, direct lookup/conversational off). The workspace only influenced temperature (0.1–0.3), BM25/vector weights, refusal threshold, and a few prompt-rule sentences.
- The prompt rules are the real value (e.g. legal verbatim clause quoting, healthcare no-diagnosis framing, accounting never estimating sums from prose), so they are kept as an internal tuning table (`DOMAIN_PRESETS`) and selected per question instead of dropped.
- The old UI/backend keys already disagreed (`other` in the frontend vs `government_compliance` backend-only), `POST /api/system/settings` accepted any arbitrary string, and `chat_sessions.domain_profile` went stale whenever the user switched workspace mid-conversation. Per-question detection removes all of that drift.
- Reusing the existing classification call adds one field to an LLM JSON response that is already produced with `temperature=0.0`, `enable_thinking=False` — no extra round trip and no extra startup latency. The heuristic pre-classifier gives predictable behavior offline and fills gaps when the LLM's domain is missing/invalid.
- Since thinking is already derived from intent in `RouteDecision`, the service now consumes `route.thinking_enabled` directly for the generation calls instead of duplicating hardcoded booleans, keeping the decision object as the single source of truth.

## Design

1. **Router (`backend/rag/router.py`)**
   - `RouteDecision.domain_hint` added (default `general_business`).
   - `DOMAIN_HINTS` enumerates the 6 preset keys.
   - `_heuristic_domain_hint()` provides keyword matching in priority order: healthcare → real estate/trades → government/compliance → legal → accounting/finance → general.
   - The LLM classification prompt now requests a `domain` key with guidance for each preset; `max_tokens` raised from 220 to 260.
   - Parsing rule: valid LLM `domain` wins (`other` normalizes to `general_business`); invalid/missing falls back to the heuristic hint, then to `general_business`.
   - When a heuristic override replaces the LLM's intent (protecting conversational, tabular, and direct-lookup behavior), the override decision inherits the LLM's valid domain hint.
   - When the LLM is disabled/unavailable, the heuristic route already carries its heuristic domain hint.

2. **RAG service (`backend/rag/service.py`)**
   - `answer_stream` routes first, then resolves `preset = get_domain_preset(route.domain_hint)`. The `domain_profile` argument and `get_domain_profile()` app-setting reader are removed.
   - The `route` SSE event now also reports `domain_hint`.
   - `route.thinking_enabled` is threaded into `_stream_conversational`, `_stream_direct_lookup`, `_stream_multihop`, and `_stream_tabular` (optional keyword parameters with behavior-preserving defaults) and passed to `stream_chat` / SQL-generation `chat_completion`. The thinking fallback status message still works.
   - Preset prompt rules, temperature, retrieval weights, and refusal threshold apply exactly as before — just selected from the question.

3. **Settings and API surface**
   - `GET/POST /api/system/settings` no longer return or accept `domain_profile`/`domain_profiles`. Old rows may remain in `app_settings`; they are simply ignored.
   - `ChatRequest` no longer has `domain_profile` (extra JSON keys are ignored by Pydantic, so older callers keep working).
   - SQLite defaults no longer seed `domain_profile`/`domain_profiles`; `DOMAIN_PROFILES` was removed.
   - `chat_sessions.domain_profile` column and helpers remain for schema compatibility and now record the detected preset key at session creation.

4. **Frontend**
   - Onboarding is a 3-step flow (Welcome/system check → model download → folders); the workspace picker step (`DomainStep.tsx`) is deleted.
   - Settings drawer loses the Workspace section and its save handler.
   - Chat requests no longer send `domain_profile`; the overview popover no longer shows Workspace; workspace constants/labels and settings/chat-session type fields are removed.

5. **Tests added/updated**
   - `backend/tests/test_rag_router.py`: heuristic domain hints, LLM `domain` parsing from the classification call, invalid-domain fallback to heuristic/general, and override preservation of LLM domain hint.
   - `backend/tests/test_question_driven_tuning.py`: `RAGService.answer_stream` resolves the preset from `route.domain_hint` (and emits it on the route event), threads `thinking_enabled`, and falls back to `general_business` for unknown hints.

## Files Changed

- `backend/rag/router.py`
- `backend/rag/service.py`
- `backend/api/chat.py`
- `backend/api/system.py`
- `backend/storage/sqlite_store.py`
- `backend/tests/test_rag_router.py`
- `backend/tests/test_question_driven_tuning.py` (new)
- `src/components/onboarding/OnboardingFlow.tsx`
- `src/components/onboarding/DomainStep.tsx` (deleted)
- `src/components/settings/SettingsDrawer.tsx`
- `src/App.tsx`
- `src/lib/constants.ts`
- `src/lib/api.ts`
- `AGENTS.md`

## Tradeoffs and Follow-Ups

- **Misdetection:** an ambiguous question falls back to `general_business` rules, which are safe but less specialized. The heuristic hints and LLM prompt reduce this; detection is per-turn (no sticky per-session state) to keep behavior simple.
- **Session metadata:** `chat_sessions.domain_profile` is still populated only at session creation. It is informational only and not used for tuning; updating it per turn would need a small extra write and is not required for correctness.
- **SQL generation prompt:** the tabular SQL generator still uses a generic DuckDB prompt and does not inject accounting preset rules; the accounting rules apply to prose answers/fallback lookups. Worth revisiting if SQL generation quality needs domain hints.
- **Dead preset fields:** `strict_citation` and `disclaimer` in `DomainPreset` remain unused from before; left untouched to keep this change focused.

## Verification

- Relevant backend tests: `test_rag_router.py`, `test_question_driven_tuning.py`, `test_rag_prompts.py`, `test_rag_sql.py`, `test_rag_agent.py`, `test_rag_retriever.py`, `test_context_manager.py` — all pass.
- Full backend suite: run `.\backend\.venv\Scripts\python.exe -m pytest backend/tests -q`.
- Frontend: `npm run build` (`tsc --noEmit && vite build`) passes.
