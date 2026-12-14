"""Custom JSON encoder and decoder for TPSA objects."""

import json
from typing import Any


class TpsaJSONEncoder(json.JSONEncoder):
    @classmethod
    def _prepare(cls, obj):
        if isinstance(obj, complex):
            return {'__complex__': [obj.real, obj.imag]}

        if isinstance(obj, tuple):
            return {'__tuple__': [cls._prepare(v) for v in obj]}

        if isinstance(obj, list):
            return [cls._prepare(v) for v in obj]

        if isinstance(obj, dict):
            if all(isinstance(k, str) for k in obj) and not any(
                k in obj for k in ('__complex__', '__tuple__', '__dict__')
            ):
                return {k: cls._prepare(v) for k, v in obj.items()}

            return {'__dict__': [[cls._prepare(k), cls._prepare(v)] for k, v in obj.items()]}

        return obj

    def iterencode(self, o: Any, _one_shot=False):  # noqa: FBT002
        return super().iterencode(self._prepare(o), _one_shot)


class TpsaJSONDecoder(json.JSONDecoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, object_hook=self._object_hook, **kwargs)

    @staticmethod
    def _object_hook(obj):
        if '__complex__' in obj:
            return complex(*obj['__complex__'])

        if '__tuple__' in obj:
            return tuple(obj['__tuple__'])

        if '__dict__' in obj:
            return dict(obj['__dict__'])

        return obj
