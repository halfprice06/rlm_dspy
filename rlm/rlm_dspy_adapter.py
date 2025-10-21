"""Utilities to pair RLM_REPL with DSPy."""

from __future__ import annotations

import inspect
import os
import textwrap
from collections import UserDict
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Optional, Type, get_type_hints

import dspy
from pydantic import BaseModel

from rlm.rlm_repl import RLM_REPL, RLMResult


def _coerce_to_type(value: Any, target: Optional[Type[Any]]) -> Any:
    if target is None:
        return value
    try:
        if issubclass(target, BaseModel):
            if isinstance(value, target):
                return value
            if isinstance(value, dict):
                return target.model_validate(value)
        if is_dataclass(target):
            if isinstance(value, target):
                return value
            if isinstance(value, (dict, UserDict)):
                return target(**value)
    except TypeError:
        pass
    return value


def _serialize_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump()
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return {"value": value}


@dataclass
class RLMAdapter(dspy.adapters.Adapter):
    """DSPy adapter that routes completions through RLM_REPL."""

    rlm_kwargs: dict[str, Any]
    last_result: Optional[RLMResult] = None
    def __post_init__(self) -> None:
        kwargs = dict(self.rlm_kwargs)
        kwargs.setdefault("enable_logging", False)
        self._rlm = RLM_REPL(**kwargs)

    def __call__(self, lm, lm_kwargs, signature, demos, inputs):  # type: ignore[override]
        schema = self._build_schema_config(signature)
        self._rlm.set_schema(**schema)

        input_vars = self._prepare_input_locals(inputs, signature)
        context_text = input_vars.pop("__prompt__", "")

        result = self._rlm.completion(
            context=context_text,
            query=context_text,
            initial_locals=input_vars,
            input_aliases=list(input_vars.keys()),
        )
        self.last_result = result

        payload = result.final_var_value or result.final_text
        payload = self._normalize_payload(payload, signature)
        return [payload]

    def _normalize_payload(self, payload: Any, signature) -> dict[str, Any]:
        output_fields = getattr(signature, "output_fields", {})
        type_hints = self._get_signature_type_hints(signature)
        if not output_fields:
            return {"value": _serialize_payload(payload)}

        if len(output_fields) == 1:
            field_name, field = next(iter(output_fields.items()))
            target = type_hints.get(field_name, getattr(field, "annotation", None))

            coerced = _coerce_to_type(payload, target)
            if isinstance(coerced, BaseModel):
                return {field_name: coerced}
            if is_dataclass(coerced):
                return {field_name: coerced}
            if isinstance(coerced, dict):
                return {field_name: coerced}
            return {field_name: _serialize_payload(coerced)}

        if isinstance(payload, dict):
            structured: dict[str, Any] = {}
            for name, field in output_fields.items():
                target = type_hints.get(name, getattr(field, "annotation", None))
                coerced = _coerce_to_type(payload.get(name), target)
                structured[name] = _serialize_payload(coerced)
            return structured

        return {"value": _serialize_payload(payload)}

    def _build_schema_config(self, signature) -> dict[str, Any]:
        output_fields = getattr(signature, "output_fields", {})
        signature_doc = inspect.getdoc(signature)
        type_hints = self._get_signature_type_hints(signature)
        if not output_fields:
            return {
                "prompt": self._format_schema_prompt({}, signature_doc),
                "failure_prompt": self._format_failure_prompt({}, signature_doc),
                "setup_code": None,
                "expected_type": None,
                "validator": None,
            }

        expected_type: Optional[Type[Any]] = dict
        validator: Optional[Any] = None

        annotations: list[tuple[str, Any]] = []
        for name, field in output_fields.items():
            annotation = type_hints.get(name, getattr(field, "annotation", None))
            annotations.append((name, annotation))

        if len(output_fields) == 1:
            output_name, annotation = annotations[0]
            if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
                expected_type = None

                def validator(value, model=annotation):
                    if isinstance(value, model):
                        return model.model_validate(value)
                    if isinstance(value, dict):
                        return model.model_validate(value)
                    raise ValueError(
                        f"Expected {model.__name__} compatible dict, got {type(value)}"
                    )

                return {
                    "prompt": self._format_schema_prompt(annotation, signature_doc),
                    "failure_prompt": self._format_failure_prompt(annotation, signature_doc),
                    "setup_code": None,
                    "expected_type": expected_type,
                    "validator": validator,
                }

        return {
            "prompt": self._format_schema_prompt(output_fields, signature_doc),
            "failure_prompt": self._format_failure_prompt(output_fields, signature_doc),
            "setup_code": None,
            "expected_type": expected_type,
            "validator": validator,
        }

    def _format_schema_prompt(self, outputs: Any, docstring: Optional[str] = None) -> str:
        docstring_block = ""
        if docstring:
            docstring_block = textwrap.dedent(docstring).strip()

        if inspect.isclass(outputs) and issubclass(outputs, BaseModel):
            schema = outputs.model_json_schema()
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            lines = [
                f"- {name}: {info.get('title', info.get('type', 'any'))}"
                for name, info in properties.items()
            ]
            required_line = f"Required fields: {', '.join(required)}" if required else ""
            body = "\n".join(lines + ([required_line] if required_line else []))
            return textwrap.dedent(
                f"""
                {docstring_block}

                Always build a Python dictionary named `result` with these fields:
                {body}

                Populate each field with the correct type and return the dictionary via FINAL_VAR("result").
                Do not wrap it inside another object.
                """
            ).strip()

        if isinstance(outputs, dict):
            lines = []
            for name, field in outputs.items():
                annotation = getattr(field, "annotation", None)
                type_name = self._describe_annotation(annotation)
                lines.append(f"- {name}: {type_name}")
            schema_block = "\n".join(lines)
            return textwrap.dedent(
                f"""
                {docstring_block}

                Always build a Python dictionary named `result` that matches the following schema:
                {schema_block}

                Return this dictionary via FINAL_VAR("result"). Do not wrap it in another object.
                """
            ).strip()

        return textwrap.dedent(
            """
            Build a Python dictionary named `result` that satisfies the expected schema and return it via FINAL_VAR("result").
            """
        ).strip()

    def _format_failure_prompt(self, outputs: Any, docstring: Optional[str] = None) -> str:
        base_prompt = (
            "The previous `FINAL_VAR` value was invalid: {error}.\n"
            "Revisit the required schema, rebuild the `result` dictionary, and verify its structure (print types/lengths) before calling FINAL_VAR again."
        )
        schema_prompt = self._format_schema_prompt(outputs, docstring)
        return textwrap.dedent(
            f"""
            {base_prompt}
            {schema_prompt}
            """
        ).strip()

    def _describe_annotation(self, annotation: Optional[Type[Any]]) -> str:
        if annotation is None:
            return "(any)"
        if inspect.isclass(annotation):
            return annotation.__name__
        return str(annotation)

    def _prepare_input_locals(self, inputs: dict[str, Any], signature) -> dict[str, Any]:
        locals_dict: dict[str, Any] = {}
        prompt = inputs.get("context") or inputs.get("prompt") or ""
        locals_dict["__prompt__"] = prompt

        input_fields = getattr(signature, "input_fields", {})
        for name in input_fields:
            if name in inputs:
                locals_dict[name] = inputs[name]

        for name, value in inputs.items():
            if name not in locals_dict and name not in {"prompt"}:
                locals_dict[name] = value

        return locals_dict

    def _get_signature_type_hints(self, signature) -> dict[str, Any]:
        module = inspect.getmodule(signature)
        globalns = vars(module) if module else {}
        try:
            return get_type_hints(signature, globalns=globalns)
        except Exception:
            return {}


def configure_dspy_with_rlm(*, model: Optional[str] = None, provider: Optional[str] = None, **rlm_kwargs) -> RLMAdapter:
    """Register RLM_REPL as the DSPy backend and return the adapter instance."""

    if model is not None:
        rlm_kwargs.setdefault("model", model)

    if provider is not None:
        rlm_kwargs.setdefault("provider", provider)

    provider_name = rlm_kwargs.get("provider", "openai")
    env_var = "OPENAI_API_KEY" if provider_name == "openai" else "ANTHROPIC_API_KEY"
    if not os.getenv(env_var):
        raise RuntimeError(f"{env_var} must be set to use RLM with DSPy.")

    adapter = RLMAdapter(rlm_kwargs=rlm_kwargs)
    base_model = model or rlm_kwargs.get("model", "gpt-5-mini")
    # DSPy currently expects OpenAI-compatible kwargs; leave provider-specific config to RLM_REPL.
    base_lm_kwargs = {"model": base_model, "temperature": 1.0, "max_tokens": 16000}
    dspy.settings.configure(lm=dspy.LM(**base_lm_kwargs), adapter=adapter)
    return adapter

