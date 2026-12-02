"""Actor decoding settings submitted as part of a DRSI solver candidate."""


def _token_ceiling(value):
    if type(value) is not int or value < 1:
        raise ValueError('Actor output ceiling must be a positive integer')
    return value


def baseline_settings(max_output_tokens=32768):
    return {'temperature': 0.0, 'top_p': 1.0, 'max_output_tokens': _token_ceiling(max_output_tokens),
            'enable_thinking': False}


def settings_schema(max_output_tokens=32768):
    fields = {
        'temperature': {'type': 'number', 'minimum': 0, 'maximum': 2},
        'top_p': {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1},
        'max_output_tokens': {'type': 'integer', 'minimum': 1, 'maximum': _token_ceiling(max_output_tokens)},
        'enable_thinking': {'type': 'boolean'},
    }
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def validate_settings(value, *, max_output_tokens=32768):
    """Return a detached, canonical JSON object for request, cache and evidence identity."""
    ceiling = _token_ceiling(max_output_tokens)
    if not isinstance(value, dict) or value.keys() != {'temperature', 'top_p', 'max_output_tokens', 'enable_thinking'}:
        raise ValueError('Expected temperature, top_p, max_output_tokens and enable_thinking')
    temperature, top_p = value['temperature'], value['top_p']
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError('Actor temperature must be a finite number in [0, 2]')
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        raise ValueError('Actor top_p must be a finite number in (0, 1]')
    tokens, thinking = value['max_output_tokens'], value['enable_thinking']
    if type(tokens) is not int or not 1 <= tokens <= ceiling:
        raise ValueError(f'Actor max_output_tokens must be an integer in [1, {ceiling}]')
    if type(thinking) is not bool:
        raise ValueError('Actor enable_thinking must be a boolean')
    return {'temperature': float(temperature) if temperature else 0.0, 'top_p': float(top_p),
            'max_output_tokens': tokens, 'enable_thinking': thinking}
