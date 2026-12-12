# LLM evaluation: final cases

Prompt understand_task version 3.1.

## Task understanding

| Model ID | Provider | Cases | Type | Target | Metric | Refusal | Valid 1st try | Calls/case | Tokens/call | Seconds/call |
|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | gemini | 20/20 | 100% (17/17) | 100% (17/17) | 100% (17/17) | 95% (19/20) | 95% (19/20) | 1.05 | 2040 | 3.35 |
| openai/gpt-oss-120b | groq | 20/20 | 100% (17/17) | 88% (15/17) | 100% (17/17) | 95% (19/20) | 95% (19/20) | 1.05 | 2152 | 1.33 |
| qwen/qwen3.8-27b | groq | 5/20 | 100% (3/3) | 100% (3/3) | 100% (3/3) | 100% (5/5) | 60% (3/5) | 1.40 | 1773 | 1.15 |

## By category (all measured parts right)

| Category | gemini-3.1-flash-lite | openai/gpt-oss-120b | qwen/qwen3.8-27b |
|---|---|---|---|
| clear | 100% (7/7) | 100% (7/7) | 100% (2/2) |
| indirect | 100% (5/5) | 100% (5/5) | - |
| unclear | 100% (3/3) | 33% (1/3) | - |
| not_supported | 67% (2/3) | 67% (2/3) | 100% (2/2) |
| simple | 100% (2/2) | 100% (2/2) | 100% (1/1) |

Unclear cases: the target counts only with confidence below 0.7. No valid answer after 3 tries counts as wrong.

Not run yet: qwen/qwen3.8-27b: 15 case(s)
