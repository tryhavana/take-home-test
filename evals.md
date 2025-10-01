# Voice Intent Classifier Eval CLI

The eval CLI gives a quick snapshot of how well the voice intent classifier is performing on `data/dataset.csv`. Use it any time you change prompts, swap models, or refresh labels so you know whether accuracy moved in the right direction.

## Running the CLI

```bash
go run ./cmd/eval                # uses data/dataset.csv by default
go run ./cmd/eval -dataset path   # point to a different CSV if needed
```

The command prints four blocks:

1. **Overall metrics** – total calls evaluated, accuracy, and the manual-review rate (the share of calls where model intent ≠ human intent). Watch the manual-review rate to see if changes cut reviewer load.
2. **Per-intent table** – for each intent you get support (number of calls), precision (how often the model is right when it predicts that intent), recall (how many real calls of that intent it catches), and F1 (balance of precision/recall). Low precision points to bad auto-approvals, low recall means we are missing those intents.
3. **Confusion matrix** – rows are the human intent, columns are the model prediction. Values off the diagonal expose the exact confusions (e.g. `voice_not_interested` often misread as `voice_no_action`). Use this to prioritise prompt fixes or new examples.
4. **Timing accuracy** – compares human and model follow-up timestamps for `voice_interested` and `voice_wants_call_back`. The tool reports average and max absolute differences along with parse issues. If you see “no comparable timestamps,” clean up the timestamp formats in the dataset first.

## Typical Workflow

1. Update the dataset with fresh human labels or reviewer notes.
2. Run `go test ./...` to make sure eval logic stays green.
3. Run `go run ./cmd/eval` before and after classifier changes; capture the output in change logs or PRs.
4. Investigate any drop in recall/precision or spike in manual-review rate before shipping.

Keeping this loop tight gives you immediate feedback on prompt experiments and sets the groundwork for later confidence thresholds or RL tuning.

