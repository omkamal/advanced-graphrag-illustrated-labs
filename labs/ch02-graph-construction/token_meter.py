"""Counts LLM and embedding tokens for the lab scripts."""
import tiktoken
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler

_counter = TokenCountingHandler(
    tokenizer=tiktoken.encoding_for_model("gpt-4o-mini").encode
)
meter = CallbackManager([_counter])


def report_tokens() -> None:
    print(f"LLM tokens: {_counter.prompt_llm_token_count} prompt + "
          f"{_counter.completion_llm_token_count} completion; "
          f"embedding tokens: {_counter.total_embedding_token_count}")
