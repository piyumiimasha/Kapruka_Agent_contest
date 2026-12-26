# Kapruka Agent Contest

A chat-based shopping assistant for browsing Kapruka products, checking delivery availability, placing orders after customer approval, and tracking existing orders. The browser UI is served by FastAPI. LangGraph manages conversation state and checkout, while the Kapruka MCP server provides catalog, delivery, and order tools.

## What you can do

- Search the catalog, browse categories, and open product cards.
- Check delivery for a city, date, and known product. The assistant asks for a specific area when a city search is ambiguous.
- Start checkout from a product card or an order request. Supply details over several messages, then review, change, cancel, or approve the draft.
- Open the Kapruka payment link after a confirmed order and track an existing order by order number.
- Register or sign in, switch between chats, and reopen saved conversations or pending checkout prompts.
- Stop an eligible response or edit an earlier message to continue from that point in the conversation.

## Local setup

### Prerequisites

- Python 3.11 and a PostgreSQL database with SSL and the `vector` extension available.
- A Groq API key for chat and extraction, an OpenRouter API key for memory embeddings, and a JWT signing secret for local sessions.
- Langfuse project credentials if you want to receive the OpenTelemetry traces.

### Install the runtime

From the repository root, create a virtual environment and install the runtime versions used for this project. This setup uses HTTPX for MCP and installs the OpenTelemetry exporter directly. The older pins in [requirements.txt](requirements.txt) differ from this runtime.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install `
  "fastapi==0.111.0" "uvicorn[standard]==0.30.1" "groq==0.9.0" "httpx==0.27.0" `
  "asyncpg==0.29.0" "psycopg[binary,pool]==3.2.3" "psycopg-pool==3.3.3" `
  "langgraph==1.2.20" "langgraph-checkpoint-postgres==3.2.0" `
  "python-jose[cryptography]==3.3.0" "cryptography==42.0.8" `
  "pydantic==2.7.4" "pydantic-settings==2.15.0" "python-dotenv==1.0.1" `
  "opentelemetry-sdk==1.44.0" "opentelemetry-exporter-otlp-proto-http==1.44.0"
```

On macOS or Linux, create the environment with `python3.11 -m venv .venv`, use `.venv/bin/python`, and replace the PowerShell line continuations with backslashes.

### Configure the app

Create a `.env` in the repository root with your own values. The first four settings are required when the app imports its configuration.

```dotenv
GROQ_API_KEY=replace-me
OPENROUTER_API_KEY=replace-me
DATABASE_URL=postgresql://USER:PASSWORD@HOST:5432/DATABASE?sslmode=require
JWT_SECRET=replace-with-a-random-secret
```

| Optional settings | Purpose |
| --- | --- |
| `GROQ_ORCHESTRATOR_MODEL`, `GROQ_AGENT_MODEL` | Override the Groq models used for routing, extraction, and agent replies. |
| `OPENROUTER_BASE_URL`, `OPENROUTER_EMBEDDING_MODEL` | Configure embeddings. The database schema expects 1,536 dimensions. |
| `KAPRUKA_MCP_BASE_URL`, `KAPRUKA_DEFAULT_CURRENCY` | Override the MCP base URL or the default checkout currency, LKR. |
| `RATE_LIMIT_REQUESTS_PER_MINUTE`, `RATE_LIMIT_CREATE_ORDER_PER_HOUR` | Set the app's per-process limits, which default to 60 requests per minute and 30 order submissions per hour. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | Set the credentials and host for OpenTelemetry trace export. |

See [settings.py](config/settings.py) for the remaining defaults.

### Initialize PostgreSQL and run the server

1. In your database SQL editor, enable pgvector with `CREATE EXTENSION IF NOT EXISTS vector;` or ask your database administrator to enable it.
2. Run the four SQL blocks from [db/schema.py](db/schema.py) in order. They create `auth_users`, `user_profiles`, `episodes`, and `conversation_logs`. Use the SQL blocks directly because [db/migrate.py](db/migrate.py) currently imports a `SCHEMA_SQL` symbol that the schema module does not export.
3. Start FastAPI. It creates the chat sidebar table and the LangGraph checkpoint tables at startup.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [the chat UI](http://localhost:8000/) or [the interactive API docs](http://localhost:8000/docs). The bundled UI uses the same origin as the API. Run a single server worker for local use because the in-flight checkout guard is held in process memory. [App startup](api/main.py) · [Run guard](graph/runs.py)

### Enable LiveKit voice commands

Install the optional LiveKit SDKs in the same Python environment as the app.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-voice.txt
```

Add your LiveKit project URL and credentials to `.env`, then restart FastAPI. For local development, you can also run `livekit-server --dev` and use `ws://127.0.0.1:7880`, `devkey`, and `secret` on the same computer. [LiveKit local setup](https://docs.livekit.io/transport/self-hosting/local/)

```dotenv
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=replace-me
LIVEKIT_API_SECRET=replace-me
# Optional override
GROQ_STT_MODEL=whisper-large-v3-turbo
```

Open the chat on localhost or HTTPS in a browser with microphone access. Sign in and choose the spoken language beside the microphone. The default is **සිංහල** (Sinhala). Choose **English** for English commands or **Auto** to let Whisper detect the language for each recording. The browser remembers your choice.

Press the microphone button and say a command such as “මට රුපියල් තුන්දාහට අඩු කේක් පෙන්නන්න.” Press the microphone again to finish, or let it stop after 30 seconds. Review the transcript in the message box and select **Send**. Use the checkout buttons to review any order draft.

For **සිංහල**, use Chrome with browser speech recognition enabled. The app passes the microphone track to the browser's [speech recognition service](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition) with the Sri Lankan Sinhala locale (`si-LK`). The browser may process audio online. This path skips LiveKit and Groq for transcription. If recognition fails, the draft stays unchanged.

English, Auto and browsers without the speech recognition API use a private LiveKit room. The app transcribes the clip using the existing `GROQ_API_KEY` and returns the transcript through the room. Sinhala accuracy can be lower on this fallback. The browser loads the LiveKit client from jsDelivr when transcribing. [LiveKit byte streams](https://docs.livekit.io/transport/data/byte-streams/) · [Groq speech to text](https://console.groq.com/docs/speech-to-text)

## Try the assistant

1. Register or sign in, then ask for a product such as “Show me birthday cakes under LKR 3,000.”
2. Ask a delivery question such as “Can you deliver to Kandy tomorrow?” Include a product ID when you want to check a specific item.
3. Start a draft from a product card and reply to the checkout checklist. You can reopen the chat and continue from its saved prompt.
4. Review the summary. **Change details** returns to the checklist. **Cancel** clears the draft. **Place order** submits the reviewed details to the configured Kapruka server. If Kapruka confirms the order, the chat shows a payment link.

## LangGraph workflow

The graph loads the chat context and classifies each new request. Product discovery, delivery, order tracking, and general chat each return a reply. Checkout can pause across multiple chat requests.

```mermaid
flowchart TD
    START([Start]) --> CONTEXT["load_context"]
    CONTEXT --> CLASSIFY["classify"]

    CLASSIFY -->|Browse or search| DISCOVERY["discovery"]
    CLASSIFY -->|Check availability| DELIVERY["delivery"]
    CLASSIFY -->|Track an order| TRACK["order"]
    CLASSIFY -->|General chat| CHAT["chat"]
    CLASSIFY -->|Start checkout| DRAFT["start_checkout"]
    CLASSIFY -->|Review a saved draft| REVIEW

    DRAFT --> DETAILS{"Any missing or invalid details?"}
    DETAILS -->|Yes| COLLECT["collect_checkout<br/>Show the checklist"]
    COLLECT -.->|"interrupt()"| ANSWER(["Wait for customer details"])
    ANSWER -.->|"Resume with text"| COLLECT
    COLLECT -->|After resume| UPDATE["update_checkout<br/>Validate and save the reply"]
    UPDATE --> DETAILS

    DETAILS -->|No| REVIEW["checkout_ready<br/>Show the order summary"]
    REVIEW -.->|"interrupt()"| CHOICE(["Wait for a review action"])
    CHOICE -.->|"Resume with action"| REVIEW
    REVIEW -->|Change details| COLLECT
    REVIEW -->|Cancel and clear draft| FINISH([End])
    REVIEW -->|Place order| PLACE["place_order<br/>Call kapruka_create_order"]
    PLACE -->|Kapruka rejects the order| COLLECT
    PLACE -->|Outcome uncertain| FINISH
    PLACE -->|Confirmed payment link| EPISODE["save_order_episode"]
    EPISODE --> FINISH

    DISCOVERY --> FINISH
    DELIVERY --> FINISH
    TRACK --> FINISH
    CHAT --> FINISH
```

The boxes name the registered nodes. The diamond shows the decision shared by `start_checkout` and `update_checkout`. Dashed arrows show the pause and resume across chat requests. [Graph wiring](graph/builder.py)

The [draft-collection PNG](docs/images/mermaid-diagram.png) shows the first pause and the checklist loop.

### How checkout pauses and routes

1. **Collect details.** `start_checkout` initializes the draft. `collect_checkout` builds a checklist of missing details and calls `interrupt()`. On resume, the interrupt returns the customer's text. `update_checkout` validates the extracted fields and saves them to the draft. For example, a reply containing only a recipient name removes that item from the next checklist. [Checkout nodes](graph/checkout.py)
2. **Review the draft.** Once the details are complete, `checkout_ready` runs `review_checkout()` and pauses at a second interrupt. **Change details** goes back to collection and requires a fresh approval. **Cancel** clears the draft. **Place order** saves approval and routes to the placement node. [Review actions](graph/checkout.py)
3. **Place the order.** `place_order` sends the approved draft to Kapruka. A confirmed HTTPS checkout URL appears as a payment link in chat, and the order is recorded in memory. An explicit rejection returns to collection so the customer can correct the details and review again. A timeout or ambiguous response leaves the outcome uncertain and stops the flow without automatically resubmitting. [Order placement](graph/placement.py)

An interrupt pauses execution before its node finishes. The app saves the pause and draft in the PostgreSQL checkpointer. The chat API checks the interrupt ID and resumes the same thread with `Command(resume=...)`. LangGraph reruns the paused node from its beginning, and `interrupt()` returns the supplied text or action. Once the node returns its state update, the conditional edge reads the updated state and chooses the next node. [Checkpoint setup](api/main.py) · [Resume logic](agents/orchestrator.py)

## Project structure

| Path | Responsibility |
| --- | --- |
| [api/](api/) | FastAPI startup, authentication, chat requests, saved threads, and Stop. |
| [graph/](graph/) | Graph routing, per-chat state, checkout interrupts, placement, and checkpoint history. |
| [agents/](agents/) and [prompts/](prompts/) | Groq agents and prompts for discovery, delivery, routing, tracking, and detail extraction. |
| [kapruka_mcp/](kapruka_mcp/) | HTTP transport, rate limits, and tools for catalog, delivery, placement, and tracking. |
| [db/](db/) and [memory/](memory/) | PostgreSQL repositories, user profiles, conversation logs, and embedding-backed memory. |
| [ui/index.html](ui/index.html) | Browser chat, product cards, saved threads, review controls, and payment links. |
| [test/](test/) | Automated tests and the interactive MCP notebook. |

Each chat has its own checkpointed transcript and checkout draft. User profiles and past order episodes can inform later chats for the same account. The chat list stores titles separately and loads the conversation from its checkpoint when opened. [Memory context](memory/memory_injector.py) · [Saved chats](api/routes/threads.py)

## API overview

Registration and login return a token. Use it as `Authorization: Bearer <token>` to keep API requests and saved chats associated with the same account.

| Method and route | Purpose |
| --- | --- |
| `GET /health` | Report server status. |
| `POST /api/auth/register` | Create an account with `name`, `email`, and `password`. |
| `POST /api/auth/login` | Sign in with `email` and `password`. |
| `POST /api/chat/` | Send a `message` and optionally an existing `chat_id`. |
| `POST /api/chat/stop` | Stop an eligible in-progress response for a `chat_id`. |
| `GET /api/chat/status` | Read the current session and rate-limit status. |
| `GET /api/voice/status` | Check whether LiveKit voice input is configured. |
| `POST /api/voice/session` | Get a short-lived LiveKit token for one voice clip using a valid app session token. The optional `language` query parameter accepts `si` (default), `en`, or `auto`. |
| `GET /api/threads` | List saved chats for the account. |
| `GET /api/threads/{chat_id}/messages` | Load messages, product cards, payment links, and the current checkout prompt. |

Keep the returned `chat_id` when sending a follow-up. If the response contains `pending_checkout`, send its `id` back as `checkout_interrupt_id`. At the review stage, send the selected `checkout_action` of `confirm`, `change`, or `cancel`. A stale prompt returns HTTP 409, so the client can reload the current thread state. [Chat API](api/routes/chat.py) · [Thread API](api/routes/threads.py)

## Verification

```sh
python -m unittest discover -s test -v
```

The tests use mocked services to verify delivery, partial checkout replies, restored prompts, approval, payment links, and failure handling. [Delivery tests](test/test_delivery.py) · [Checkout tests](test/test_checkout.py) · [Order tool tests](test/test_order_mcp.py)

Run the command with the virtual environment's Python. The suite loads the app settings on import, so it still needs the required settings above. Placeholder values suffice for the mocked tests. The [MCP notebook](test/test_mcp.ipynb) is for manual checks against the configured server. Its live order cell is disabled by default.

## License

Distributed under the [MIT License](LICENSE).
