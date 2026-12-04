# Kapruka_Agent_contest

A shopping assistant for browsing Kapruka products, checking delivery availability, placing orders after customer approval, and tracking existing orders.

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

### How checkout pauses and routes

1. **Collect details.** `start_checkout` initializes the draft. `collect_checkout` builds a checklist of missing details and calls `interrupt()`. On resume, the interrupt returns the customer's text. `update_checkout` validates the extracted fields and saves them to the draft. For example, a reply containing only a recipient name removes that item from the next checklist. [Checkout nodes](graph/checkout.py)
2. **Review the draft.** Once the details are complete, `checkout_ready` runs `review_checkout()` and pauses at a second interrupt. **Change details** goes back to collection and requires a fresh approval. **Cancel** clears the draft. **Place order** saves approval and routes to the placement node. [Review actions](graph/checkout.py)
3. **Place the order.** `place_order` sends the approved draft to Kapruka. A confirmed HTTPS checkout URL appears as a payment link in chat, and the order is recorded in memory. An explicit rejection returns to collection so the customer can correct the details and review again. A timeout or ambiguous response leaves the outcome uncertain and stops the flow without automatically resubmitting. [Order placement](graph/placement.py)

An interrupt pauses execution before its node finishes. The app saves the pause and draft in the PostgreSQL checkpointer. The chat API checks the interrupt ID and resumes the same thread with `Command(resume=...)`. LangGraph reruns the paused node from its beginning, and `interrupt()` returns the supplied text or action. Once the node returns its state update, the conditional edge reads the updated state and chooses the next node. [Checkpoint setup](api/main.py) · [Resume logic](agents/orchestrator.py)

### Draft collection diagram

This snapshot shows intent routing and the checklist loop through the point where the draft is ready for review.

![LangGraph intent routing and checkout checklist loop](docs/images/mermaid-diagram.png)

### Run the workflow tests

```sh
python -m unittest discover -s test -v
```

The tests use mocked services to verify delivery, partial checkout replies, restored prompts, approval, payment links, and failure handling. [Delivery tests](test/test_delivery.py) · [Checkout tests](test/test_checkout.py) · [Order tool tests](test/test_order_mcp.py)
