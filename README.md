# Function Calling with QLoRA and Qwen3-1.7B

Can a small language model learn to choose the right tools and supply the right arguments? I fine-tuned [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) for one epoch on a single Tesla T4 in Google Colab.

On the same 500 test questions, **strict exact match rose from 52.2% to 75.4%**. The fine-tuned model got 377 questions fully correct, up from 261.

## Example

The model receives a question and a list of available tools. For this question, it needs to call the same tool twice.

> What is the weather like in Tehran and London?

```xml
<tool_call>
{"name": "get_weather", "arguments": {"city": "Tehran"}}
</tool_call>
<tool_call>
{"name": "get_weather", "arguments": {"city": "London"}}
</tool_call>
```

The notebook generates the calls. It does not contact a weather service.

## Results

Both runs used the same test examples and scoring code. Changes are in percentage points.

| Metric | Baseline | Fine-tuned | Change |
| --- | ---: | ---: | ---: |
| Valid tool calls | 84.80% | 99.20% | +14.40 |
| Function name accuracy | 79.40% | 97.60% | +18.20 |
| Argument accuracy | 65.74% | 77.25% | +11.51 |
| **Strict exact match** | **52.20%** | **75.40%** | **+23.20** |
| Normalized exact match | 55.40% | 78.20% | +22.80 |
| Unavailable tool rate | 0.47% | 0.00% | −0.47 |

A valid response has correctly paired tool tags and JSON with a function name and an arguments object. Function names and call counts must match, in any order. Argument accuracy is measured only when those names and counts are correct. The unavailable tool rate counts valid responses that mention a tool outside the supplied list.

Strict exact match requires every function name and argument to match. Call order and JSON key order do not matter. Normalized exact match also fills in missing arguments using defaults from the tool definitions.

### Where the model still struggles

Fine-tuning fixed 125 previously incorrect responses and introduced 9 new errors. Both runs missed 114 questions.

Arguments were the main remaining challenge. The fine-tuned model chose the right functions and call counts on 488 questions, but got the arguments wrong on 111 of them under strict scoring.

## Data preparation

I used [Salesforce xLAM Function Calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k).

1. Removed 375 duplicate rows with identical queries, tools, and answers, leaving 59,625 examples.
2. Checked the JSON and converted tool definitions and answers to Qwen's chat format.
3. Grouped identical queries before splitting so the same question could not appear in different splits.
4. Sampled 5,000 training, 500 validation, and 500 test examples with seed 42.
5. Filtered training and validation examples longer than 1,024 tokens. This left 4,807 training and 488 validation examples. All 500 test examples were kept.

## Training

QLoRA keeps the original model weights frozen in 4-bit precision and trains small adapters. This run updated about 1% of the model parameters. The training loss covered only the assistant's completion.

| Setting | Value |
| --- | --- |
| Quantization | 4-bit NF4 with double quantization |
| LoRA rank / alpha | 16 / 32 |
| Epochs | 1 |
| Learning rate | 0.0002 |
| Batch size / gradient accumulation steps | 1 / 8 |
| Trainable parameters | 17,432,576 |

## Run in Google Colab

1. Open the repository's notebook in Google Colab and select a GPU runtime.
2. Add your Hugging Face token to Colab Secrets as `HF_TOKEN` and grant the notebook access. Make sure your account can access the linked dataset.
3. Run the cells in order. The setup cell installs `bitsandbytes` and `trl`. Allow Google Drive access when prompted.
4. Check `MyDrive/function-calling-qlora/` for checkpoints, the saved adapter and tokenizer, and evaluation results.

To try another question after training, edit the question and tool definitions in the final section and rerun that section.

The scores above come from one run on a held-out sample of xLAM. Performance on other tools or real API requests may differ.
