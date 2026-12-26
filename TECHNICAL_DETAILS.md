# Kapruka Assistant technical guide

The assistant uses **LangGraph** to decide what runs next, **PostgreSQL** to save where each chat stopped, and **Kapruka's Model Context Protocol (MCP) tools** to look up products and submit approved orders. The browser handles text and voice input. FastAPI connects the browser to the graph.

For installation, credentials, and the API endpoint list, see the [README](README.md).

- [Request flow](#request-flow)
- [LangChain Core and LangGraph](#langchain-core-and-langgraph)
- [PostgreSQL checkpoints and checkout](#postgresql-checkpoints-and-checkout)
- [LiveKit and Sinhala speech recognition](#livekit-and-sinhala-speech-recognition)
- [Memory and retrieval](#memory-and-retrieval)
- [Groq agents and Kapruka MCP](#groq-agents-and-kapruka-mcp)
- [Concurrency and tracing](#concurrency-and-tracing)
- [Verification](#verification)

## Request flow

Consider a customer who says **“රෝස මල් පෙන්න”** (“Show me roses”), then asks **“Can you deliver the first one to Kandy tomorrow?”**

1. The [browser](ui/index.html) puts the transcript in the message box. The customer can correct it before pressing **Send**. From this point on, typed and spoken messages follow the same path.
2. The [chat endpoint](api/routes/chat.py) validates the chat UUID, resolves the session identity, and checks for a running request or pending checkout. It calls the [orchestrator](agents/orchestrator.py) with the graph stored on `app.state`.
3. On a new turn, `load_context` gathers account memory and `classify` selects an intent. For the first request, the discovery agent can translate the Sinhala request into a catalog search such as `{"q": "roses"}`.
4. The [discovery agent](agents/discovery_agent.py) parses Kapruka's results, removes duplicates, and uses `asyncio.gather()` to fetch product details and images concurrently. It returns a reply and a separate list of product cards.
5. For the follow-up, the [delivery node](graph/nodes.py) finds the latest assistant message with product cards. It supplies the names and IDs in display order so the delivery agent can resolve “the first one” and check that product, city, and date.

Opening **View details** takes a shorter path. The UI sends a message beginning with `__get_product_detail__:`. The chat endpoint calls the product tool directly, so opening the modal adds no conversational turn.

## LangChain Core and LangGraph

| Building block | How this project uses it |
| --- | --- |
| LangChain Core messages | `HumanMessage` holds customer input. `AIMessage.additional_kwargs` carries the agent name, product cards, and, when available, the payment URL. [Message serialization](graph/history.py) restores these fields when a chat reopens. |
| `RunnableConfig` | The graph receives the current chat's `thread_id` through `configurable`. Nodes can read this ID without adding it to the conversation text. |
| `StateGraph(AgentState)` | The [builder](graph/builder.py) registers Python functions as nodes. Fixed edges connect steps that always run in sequence. Conditional edges read updated state to choose a branch, such as collecting more details or opening the review. |
| `TypedDict` and `add_messages` | [AgentState](graph/state.py) declares `messages: Annotated[list, add_messages]`. The reducer merges a node's new messages into the transcript. Other fields, such as `checkout_status`, take the value returned by the node. |

This distinction matters when a chat spans multiple requests. The orchestrator resets the current turn's `products` to an empty list so a delivery reply does not repeat old cards. The original cards remain attached to the earlier assistant message for follow-up questions.

The agents call the Groq SDK directly. The [history helper](graph/nodes.py) converts up to 20 preceding messages by default into role and content pairs. It leaves card metadata and internal tool exchanges out of that history. Individual nodes can supply relevant product IDs separately.

## PostgreSQL checkpoints and checkout

A checkpoint records the graph's state and what remains to run. If a customer closes the tab while the assistant is waiting for a phone number, reopening that chat can restore the draft and the exact question, even after a server restart.

### Wiring the checkpointer

[FastAPI startup](api/main.py) opens two pools against the configured PostgreSQL database. The [application pool](db/database.py) uses `asyncpg` for users, profiles, logs, and order summaries. A separate psycopg `AsyncConnectionPool` supplies the LangGraph saver.

```python
# FastAPI lifespan, after the psycopg pool opens
checkpointer = AsyncPostgresSaver(pg_pool)
await checkpointer.setup()
app.state.graph = build_graph(checkpointer)
```

`setup()` prepares the checkpoint tables. The builder returns `g.compile(checkpointer=checkpointer)`. Each call to `graph.ainvoke(..., durability="sync")` waits for the checkpoint write before the next graph step begins.

| Identifier | Purpose |
| --- | --- |
| `user_id` | For a signed-in customer, the account UUID comes from the verified app JWT. Profiles and order summaries use this ID across chats. |
| `chat_id` | The browser selects a conversation by UUID. The API creates one if omitted. |
| `thread_id` | The API combines the two as `{user_id}_{chat_id}`. [thread_config()](graph/history.py) passes this value to LangGraph for reads, writes, and resumes. |
| `checkout_interrupt_id` | Identifies the specific unanswered prompt within the thread. A response to an outdated prompt receives HTTP 409. |

### How a paused checkout resumes

```mermaid
flowchart TD
    A["Customer starts checkout"] --> B["Validate fields and save draft"]
    B --> C{"Ready for review?"}
    C -->|No| D["Pause for details"]
    C -->|Yes| E["Pause for review"]
    D --> F[("PostgreSQL checkpoint<br/>Draft and pending interrupt")]
    E --> F
    F --> G["Reopen chat or reply in the same tab"]
    G --> H{"Does the interrupt ID match?"}
    H -->|No| I["HTTP 409. Reload current prompt"]
    H -->|Yes| J["Resume the saved node"]
    J -->|Details| B
    J -->|Change| D
    J -->|Cancel| K["Clear draft"]
    J -->|Confirm| L["Save approval, then call Kapruka"]
```

The [checkout nodes](graph/checkout.py) use two human-in-the-loop pauses. `collect_checkout` requests missing or corrected fields. `checkout_ready` runs `review_checkout()` and offers **Place order**, **Change details**, or **Cancel**. The following excerpts show opposite ends of the same pause.

```python
# collect_checkout pauses here until the customer supplies details
answer = interrupt({"stage": "details", "prompt": prompt})
```

```python
# run_orchestrator receives the validated reply on a later HTTP request
graph_input = Command(resume={checkout_interrupt_id: checkout_action or user_message})
out = await graph.ainvoke(graph_input, thread_config(session_id), durability="sync")
```

LangGraph restarts the paused node from the beginning. The code before `interrupt()` builds the prompt from saved data. On resume, `interrupt()` returns the supplied answer. The node then records both the prompt and the answer. This keeps external order submission in a separate step that runs only after approval.

Groq extracts candidate fields as JSON. Python checks product ID format, quantities, Sri Lankan phone numbers, and delivery dates using Sri Lanka's local date. It resolves the city against Kapruka's delivery areas. A change requires another review.

### Reopening, stopping, and editing

- **Reopen.** The [threads endpoint](api/routes/threads.py) checks ownership in `chat_threads`, then calls `aget_state()`. The sidebar table stores titles. The snapshot supplies messages, the draft, and any pending interrupt.
- **Stop.** The [run registry](graph/runs.py) cancels an eligible asyncio task. If the turn was unfinished, the app returns to the checkpoint before that turn. A checkout resume is protected from cancellation while it applies the customer's response.
- **Edit.** [History traversal](graph/history.py) reads `aget_state_history()` and follows parent IDs along the active branch. For a turn with a parent, `aupdate_state(start.parent_config, None)` makes the earlier state current before running the revised message. Editing the first turn starts over. Checkout answers and edits across confirmed or uncertain orders are blocked.

### What happens if placement fails

[Order placement](graph/placement.py) treats a valid HTTPS checkout link as confirmation of placement. The customer still completes payment through the link. An explicit rejection sends the draft back for correction or review. A timeout or unverifiable result sets the outcome to `unknown`.

If the server stops after approval and the next saved step is still `place_order`, the chat API cannot tell whether Kapruka received the request. It records an uncertain outcome and avoids replaying the tool call. This reduces duplicate submissions, but a local checkpoint alone cannot guarantee exactly-once execution at Kapruka.

## LiveKit and Sinhala speech recognition

The [voice controller](ui/voice.js) checks browser support and remembers the selected language in local storage. The UI currently enables the microphone only when `GET /api/voice/status` reports that LiveKit is configured. Once enabled, the selected language determines how the audio is processed.

```mermaid
sequenceDiagram
    participant UI as Browser
    participant SR as Browser speech service
    participant API as FastAPI
    participant LK as LiveKit room
    participant STT as Groq Whisper
    alt Sinhala and browser recognition available
        UI->>SR: Start microphone track with si-LK
        SR-->>UI: Final transcript
    else English, Auto, or no browser recognition API
        UI->>UI: MediaRecorder captures one clip
        UI->>API: POST /api/voice/session with language
        API->>LK: Join as transcriber
        API-->>UI: Room URL and speaker token
        UI->>LK: Join as speaker and send clip bytes
        LK->>API: kapruka.voice.clip
        API->>STT: Transcribe validated audio
        STT-->>API: Transcript
        API->>LK: Send JSON to speaker
        LK-->>UI: kapruka.voice.result
        UI->>LK: Disconnect
    end
    UI->>UI: Review or edit transcript
    UI->>API: POST /api/chat/ after Send
```

**Sinhala.** The browser uses `SpeechRecognition` or `webkitSpeechRecognition` with `lang = 'si-LK'`. It passes the microphone track directly to the recognizer and accepts a final result containing Sinhala letters. Latin letters are allowed for product names. The browser may process audio online. A recognition error leaves the draft unchanged. The app uses Whisper for Sinhala only if the browser lacks the recognition API.

**LiveKit.** The [voice endpoint](api/routes/voice.py) verifies the app session, creates a unique room name, and signs separate 60-second JWTs for `speaker` and `transcriber`. Both identities can send data in that room. Media publishing and subscription are disabled. FastAPI waits for the transcriber to connect before returning the browser token.

The browser uses `sendFile()` to transfer one completed recording. The server's byte-stream handler accepts the first clip from `speaker`, validates its type and size, then calls `groq.audio.transcriptions.create()`. English uses `en`, Auto omits the language hint, and the Sinhala fallback uses `si` with a shopping vocabulary prompt. The server returns JSON containing `text` or `error` through a targeted text stream.

| Limit | Behavior |
| --- | --- |
| Recording | The browser stops capture after 30 seconds. The server accepts WebM, Ogg, or MP4 clips up to 1 MiB and checks the received byte count. |
| Timeouts | The browser allows 45 seconds for the LiveKit transcription path. The server allows 15 seconds for clip transfer and sets a 20-second Groq client timeout with retries disabled. |
| Session cleanup | One active room per app session and 16 per process. The server disconnects when the speaker leaves or the 60-second room task times out after connection. Cancellation stops the browser's microphone tracks. |

## Memory and retrieval

The customer can open a fresh chat and keep account preferences while starting with a separate transcript and checkout draft.

| Memory | What it stores | How it is used |
| --- | --- | --- |
| Short-term | Messages and checkout state in the current thread's checkpoints | Reconstruct the conversation, resolve follow-ups, and resume checkout. |
| Semantic | Preferred city, interests, dislikes, and recipient information in `user_profiles` | [Profile loading](memory/semantic_memory.py) retrieves facts for the signed-in account. |
| Episodic | A summary of a placed order, its metadata, and an embedding in `episodes` | Retrieve relevant past orders for the current customer. |

After a successful placement, `save_order_episode` summarizes the item count, city, and delivery date. [Episodic memory](memory/episodic_memory.py) calls OpenRouter's embeddings endpoint for the summary and for future queries. The [schema](db/schema.py) expects 1,536 dimensions.

The [pgvector query](db/episode_repository.py) filters by `user_id` and computes cosine similarity as `1 - (embedding <=> query_vector)`. By default it returns up to five matches with similarity of at least 0.75. If embedding or vector search fails, or no match qualifies, the app retrieves recent episodes for that account.

The [memory injector](memory/memory_injector.py) combines the profile, retrieved summaries, and the current process's cart context for the prompt. The checkout draft has its own persisted cart. Kapruka's tools supply current catalog and delivery information.

## Groq agents and Kapruka MCP

The [classifier](utils/intent_classifier.py) checks rules for common requests, including Sinhala delivery questions. When the rules are inconclusive, the graph checks keyword overrides and whether the customer is answering a delivery question. Groq handles the remaining ambiguous cases. An unrecognized label defaults to search.

| Route | Execution |
| --- | --- |
| [Discovery](agents/discovery_agent.py) | Browse categories or search products using catalog filters. The model can run up to five rounds. Python parses and enriches the returned cards. |
| [Delivery](agents/delivery_agent.py) | Resolve city names and check availability. Simple city questions can use a direct lookup. Ambiguous areas prompt a follow-up. |
| [Tracking](agents/order_agent.py) | The graph node named `order` handles the `track` intent. Its only model-callable tool is `kapruka_track_order`. |
| [New order](graph/checkout.py) | The `order` intent starts the checkout graph. Only the approved placement node calls `kapruka_create_order`. |
| [General chat](agents/orchestrator.py) | Answer greetings and preference statements directly without shopping tools. |

The [model settings](config/settings.py) default to `openai/gpt-oss-20b` for fallback classification, discovery, delivery, and profile extraction. They use `openai/gpt-oss-120b` for direct replies, tracking, and checkout extraction. Voice transcription defaults to `whisper-large-v3-turbo` on the LiveKit path.

### How a tool call reaches Kapruka

1. The agent supplies function schemas to Groq. When the model requests a tool, Python parses the JSON arguments and dispatches the named function.
2. The [HTTPX client](kapruka_mcp/mcp_client.py) initializes an MCP session at `/mcp` and caches the returned session ID in the process. This ID belongs to the Kapruka connection and is separate from the customer's JWT and graph thread.
3. The client sends JSON-RPC `tools/call` with the tool name and arguments. It accepts JSON or server-sent events. The agent can return the result to Groq with the matching tool call ID for another round.
4. On session expiry, a read-only request can initialize a new session and retry once. [Order creation](kapruka_mcp/tools/create_order.py) passes `read_only=False`, which disables automatic session retries and HTTP redirects for submission.

## Concurrency and tracing

- **Authentication.** [Registration and login](api/routes/auth.py) issue a signed bearer token. [Session middleware](api/middleware/auth.py) reads the account identity from that token. The voice session endpoint rejects a missing or invalid token.
- **Concurrent requests.** FastAPI registers a task for each active chat before inspecting its checkpoint. A competing turn in that chat receives HTTP 409. The [sliding-window limiter](kapruka_mcp/rate_limiter.py) defaults to 60 MCP tool requests per minute and 30 creation attempts per hour. The task registry, rate counters, and voice room limits are process-local. Multiple workers would need shared coordination to enforce these limits across the deployment.
- **Background work.** After returning a normal chat response, FastAPI schedules `post_turn` to write both sides of the exchange to [conversation logs](memory/short_term.py) and extract durable profile preferences. Reloading a conversation reads the graph checkpoint independently of this background work.
- **Observability.** With Langfuse credentials configured, the [OpenTelemetry exporter](utils/tracer.py) batches spans for graph steps, model calls, and tool requests. A [ContextVar](graph/context.py) carries the current trace without serializing it into a checkpoint. Trace data can include message excerpts, tool arguments, and token counts. Use synthetic customer details when demonstrating traces.

## Verification

From the repository root, use the Python environment described in the [setup instructions](README.md#local-setup) and Node.js for the browser tests.

```sh
python -m unittest discover -s test -v
node --test test/voice.test.js
```

The [checkout tests](test/test_checkout.py) use LangGraph's `InMemorySaver` to exercise pause and resume, changed drafts, duplicate requests, and interrupted placement. The [voice backend tests](test/test_voice.py) mock Groq. The [browser tests](test/voice.test.js) simulate recognition events, cancellation, and language selection.

Two manual checks cover behavior outside those test doubles.

1. **PostgreSQL persistence.** Start checkout and leave a details prompt unanswered. Restart FastAPI against the same database, sign in with the same account, and reopen the chat. Verify the prompt and previously entered details survive. Complete the draft and select **Cancel** at review to avoid a live order.
2. **Voice routing.** In Chrome, record “රෝස මල් පෙන්න” with Sinhala selected. Check that the draft receives the transcript without a request to `/api/voice/session`. Switch to English and record another command. The browser should request a session with `language=en`. Neither recording should send a chat message until you press **Send**.
