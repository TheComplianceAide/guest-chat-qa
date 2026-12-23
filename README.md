# Guest Chat QA

Guest Chat QA uses Playwright to test whether a signed-out visitor can ask a question and get a relevant answer. It records what appeared in Chromium so you can distinguish a completed exchange from a login prompt, a verification challenge or a service error.

## Chatbot directory

[Browse 3,303 listings](data/All-listings.csv) · [Download the CSV](https://raw.githubusercontent.com/TheComplianceAide/guest-chat-qa/main/data/All-listings.csv) · [Sources and attribution](data/README.md)

The snapshot includes 2,728 Hugging Face Spaces and 575 vendor websites. Guest access is untested in this directory. The separate browser comparison covers ten named products.

## Get started

Use Python 3.12. These commands install the dependencies and run the local tests on macOS or Linux.

```sh
git clone https://github.com/TheComplianceAide/guest-chat-qa.git
cd guest-chat-qa
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
python -m playwright install chromium
python -m pytest -q
```

The tests use local pages. One test skips unless you set up the [local Qwen model](LOCAL.md). Running the tests never messages a public chatbot.

## Choose a test

| Command | What it does | Evidence |
| --- | --- | --- |
| `verify-local` | Asks a fictional store about returns and express shipping using a local model | Checks the browser conversation against server records and the expected policy |
| `compare-ten` | Opens ten named consumer products in fresh browser contexts and tries one question where guest chat is available | Records screenshots, accessible page text, event timestamps and a JSON result per product |

The [local demo guide](LOCAL.md) includes the model download, optional recording and all test commands.

### Live comparison

This command contacts third-party services and can send **what model are you** to each available guest chat. It uses the services' regular web interfaces. Review the applicable terms before running it.

```sh
python main.py compare-ten --visible --out "guest-runs/$(date +%Y%m%d-%H%M%S)"
```

The fixed sample covers ChatGPT, Google Gemini, Perplexity, Duck.ai, KoalaChat, Claude, Microsoft Copilot, Poe, ChatGOT and Qwen Chat. The ChatGOT check follows its migration link for the access check only. The runner uses no saved profile, supplies no birth year and leaves human verification to the site. It does not take a target list or send messages through the catalog commands.

### Interpret a run

Open `results.json` and inspect the matching numbered folder. The command expects a new output directory each time.

- `attempted` means the tool tried the send action. The page can still block delivery.
- `prompt_visible` means the question appeared in the conversation.
- `relevant_reply` requires an answer that addresses the question. A reply can acknowledge that the model version is unknown. Model identities are self-reported.
- `evidence_source=completed_conversation` means the reader paired the exact prompt with a completed assistant turn on the final screen.
- A login screen, outage or challenge describes that session. Check the screenshots before drawing conclusions about product behavior.

The reader uses English text and product-specific controls. UI changes can cause missed answers. Generated screenshots, page text, recordings and database files may contain session details. Keep them private unless you have reviewed them.

## Catalog and attribution

The original catalog commands remain available through `python main.py --help`. Detection alone leaves guest access untested. The live comparison and local demo store their results separately from the catalog.

Guest Chat QA builds on [ralenjor/chatfinder at 8cbafcf](https://github.com/ralenjor/chatfinder/tree/8cbafcfdc13a8f9be45ee3f678ec2ffa189ebd76). This edition adds the local test app, guest reply verification, a fixed browser comparison, evidence capture and regression tests. The original copyright notice and [MIT license](LICENSE) are retained.
