"""Fail-closed metering for synchronous LLM calls. Prices are USD per million tokens.
MODEL_PRICING_JSON example: {"gpt-6-luna":{"input":1.0,"output":2.0}}
Example prices are illustrative, NOT verified provider rates.
"""
import json
import os
from model_budget import ModelBudget, BudgetConfigurationError, _nonnegative_decimal

MAX_PROMPT_BYTES = 18000
MAX_OUTPUT = 1024


def configured_model_prices(model):
    try:
        entries = json.loads(os.environ['MODEL_PRICING_JSON'])
        item = entries[model]
        input_price = item['input']
        output_price = item['output']
    except (KeyError, ValueError, TypeError) as exc:
        raise BudgetConfigurationError('Missing or invalid explicit model pricing for ' + str(model)) from exc
    return (
        _nonnegative_decimal(input_price, "input price"),
        _nonnegative_decimal(output_price, "output price"),
    )


def _usage(response, provider):
    if provider == 'openai':
        u = response.usage
        return u.input_tokens, u.output_tokens
    if provider == 'groq':
        u = response.usage
        return u.prompt_tokens, u.completion_tokens
    if provider == 'gemini':
        u = response.usage_metadata
        return u.prompt_token_count, u.candidates_token_count + (getattr(u, 'thoughts_token_count', 0) or 0)
    if provider == 'together':
        u = getattr(response, 'usage_metadata', None)
        if isinstance(u, dict):
            return u['input_tokens'], u['output_tokens']
        if u is not None and hasattr(u, 'input_tokens') and hasattr(u, 'output_tokens'):
            return u.input_tokens, u.output_tokens
        # LangChain responses sometimes put provider usage in response_metadata.
        metadata = getattr(response, 'response_metadata', None) or {}
        usage = metadata.get('token_usage') or metadata.get('usage') or {}
        if isinstance(usage, dict):
            return (usage.get('prompt_tokens', usage.get('input_tokens')),
                    usage.get('completion_tokens', usage.get('output_tokens')))
        raise BudgetConfigurationError('Together AI response has no usable token usage')
    raise BudgetConfigurationError('Unsupported provider')


def metered_call(model, provider, prompt, output_limit, operation):
    """Reserve before request, settle from provider usage, retain on uncertain errors.

    Uses a deliberately pessimistic input allowance of 2 tokens per UTF-8 byte,
    plus 512 envelope tokens; hard prompt byte cap bounds this estimate.
    This is an operational bound, not a tokenizer-verified billing guarantee.
    """
    encoded = prompt.encode('utf-8')
    if len(encoded) > MAX_PROMPT_BYTES:
        raise BudgetConfigurationError('Model prompt exceeds maximum allowed size')
    output_limit = int(output_limit)
    if not 1 <= output_limit <= MAX_OUTPUT:
        raise BudgetConfigurationError('Model output token limit is invalid')
    input_price, output_price = configured_model_prices(model)
    budget = ModelBudget()
    reservation = budget.reserve(model, len(encoded) * 2 + 512, output_limit,
                                 input_price, output_price)
    try:
        response = operation()
        used_in, used_out = _usage(response, provider)
        if not isinstance(used_in, int) or not isinstance(used_out, int):
            raise BudgetConfigurationError('Provider did not return integer token usage')
        budget.settle(reservation, used_in, used_out, input_price, output_price)
        return response
    except BaseException:
        budget.mark_uncertain(reservation)
        raise
