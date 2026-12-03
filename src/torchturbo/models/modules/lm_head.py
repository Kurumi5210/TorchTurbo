from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from inspect import signature
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.overrides import TorchFunctionMode


def _output_head(model: nn.Module) -> nn.Module | None:
    getter = getattr(model, "get_lm_head", None)
    return getter() if getter is not None else getattr(model, "lm_head", None)


def _detached_linear(input, weight, bias=None):
    return F.linear(input, weight.detach(), bias.detach() if bias is not None else None)


_chunked_heads = ContextVar("chunked_lm_heads", default=())


class _NoopLMHead(nn.Identity):
    def forward(self, input: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        return input


class ChunkedHeadMixin:
    """Bypass the vocabulary projection before module hooks can unshard the head."""

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self in _chunked_heads.get():
            if args:
                return args[0]
            return kwargs["input"] if "input" in kwargs else kwargs["x"]
        return super().__call__(*args, **kwargs)


class LMHead(ChunkedHeadMixin, nn.Linear):
    """Linear output head that can project without updating its own parameters."""

    @staticmethod
    def is_registered(model: nn.Module) -> bool:
        """Return whether the model registered its shared MTP output head."""
        return getattr(model, "_torchturbo_shared_mtp_head", False)

    @classmethod
    def prepare(cls, model: nn.Module) -> None:
        """Resolve the model's output head and adapt it before LoRA or sharding."""
        head = _output_head(model)
        if type(head) is nn.Linear:
            head.__class__ = cls

    @staticmethod
    @contextmanager
    def bypass(model: nn.Module) -> Iterator[nn.Module]:
        """Yield the real head while the model returns its projection inputs for chunked CE."""
        head = _output_head(model)
        with ExitStack() as stack:
            if LMHead.is_registered(model) and isinstance(head, ChunkedHeadMixin):
                token = _chunked_heads.set((*_chunked_heads.get(), head))
                stack.callback(_chunked_heads.reset, token)
            else:
                # Custom heads can access their registered module while the attribute is shadowed.
                path = next(name for name, module in model.named_modules() if module is head)
                parent_path, _, name = path.rpartition(".")
                parent = model.get_submodule(parent_path)
                object.__setattr__(parent, name, _NoopLMHead())
                stack.callback(object.__delattr__, parent, name)
            yield head

    def forward(
        self, input: torch.Tensor, *, detach_weight: bool = False
    ) -> torch.Tensor:
        if detach_weight:
            return _detached_linear(input, self.weight, self.bias)
        return super().forward(input)


_current_drafts = ContextVar("mtp_draft_states", default=None)


class _DraftProjections(TorchFunctionMode):
    """Track draft token selections and detach a plain Linear used without model preparation."""

    def __init__(self, drafts, raw_weight):
        super().__init__()
        self.drafts = drafts
        self.raw_weight = raw_weight

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.linear and len(args) >= 2 and args[1] is self.raw_weight and _is_draft(self.drafts, args[0]):
            return _detached_linear(*args, **(kwargs or {}))
        result = func(*args, **(kwargs or {}))
        if func is torch.Tensor.__getitem__ and _is_draft(self.drafts, args[0]):
            self.drafts.add(result)
        return result


def _is_draft(drafts, tensor):
    return _current_drafts.get() is drafts and isinstance(tensor, torch.Tensor) and tensor in drafts


def register_mtp_head(
    model_cls: type[nn.Module], producer_name: str, output_field: str | None = None,
    *, direct_inputs: bool = False,
) -> None:
    """Register a shared head. Set direct_inputs when the producer tensors go straight to the head."""
    forward = model_cls.forward
    flag_index = tuple(signature(forward).parameters).index("mtp_detach_heads") - 1

    @wraps(forward)
    def wrapped(model, *args, **kwargs):
        enabled = args[flag_index] if len(args) > flag_index else kwargs.get("mtp_detach_heads", False)
        if not enabled and _current_drafts.get() is None:
            return forward(model, *args, **kwargs)

        producer = getattr(model, producer_name) if enabled else None
        head = _output_head(model) if producer is not None else None
        bypassed = isinstance(head, nn.Identity) or head in _chunked_heads.get()
        drafts = set() if head is not None and not bypassed else None
        with ExitStack() as stack:
            stack.callback(_current_drafts.reset, _current_drafts.set(drafts))
            if drafts is None:
                return forward(model, *args, **kwargs)

            raw_weight = head.weight if type(head) is nn.Linear else None
            needs_mode = raw_weight is not None or not direct_inputs

            def capture(module, inputs, output):
                if _current_drafts.get() is not drafts:
                    return
                states = getattr(output, output_field, None) if output_field else output
                states = (states,) if isinstance(states, torch.Tensor) else states
                if not states:
                    return
                if not drafts and needs_mode:
                    stack.enter_context(_DraftProjections(drafts, raw_weight))
                drafts.update(states)

            def head_kwargs(module, inputs, kwargs):
                if inputs and _is_draft(drafts, inputs[0]):
                    # Checkpoint replay receives the same choice as the original call.
                    return inputs, {**kwargs, "detach_weight": True}

            stack.enter_context(producer.register_forward_hook(capture))
            if raw_weight is None:
                stack.enter_context(head.register_forward_pre_hook(head_kwargs, with_kwargs=True, prepend=True))
            return forward(model, *args, **kwargs)

    model_cls.forward = wrapped
    model_cls._torchturbo_shared_mtp_head = True
