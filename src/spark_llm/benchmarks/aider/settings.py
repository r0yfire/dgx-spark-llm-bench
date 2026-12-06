"""Aider's model settings for the served model (aider-polyglot.sh model_settings, 93-133): the checks of the run's
thinking, effort and token settings, then the YAML file Aider reads (`--read-model-settings`), byte for byte the
oracle's. The model's own part (its sampling and its chat template's thinking switches) is its model file's `aider`
table (schema.AiderSettings), which replaces the oracle's `case` on the model's name; a model without one is refused
as the oracle refuses a name it has no branch for."""

import re

from spark_llm.schema import AiderSettings

_TOKENS = re.compile(r"[1-9][0-9]*")  # [[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]]
THINKING = {"on": "true", "off": "false"}


class Refused(Exception):
    """A setting model_settings refuses: the oracle's `die` message."""


def check_run_settings(*, thinking: str, effort: str, max_tokens: str) -> None:
    """model_settings' first three checks, in its order: AIDER_THINKING is on or off, AIDER_MAX_TOKENS a number of
    tokens, and an AIDER_EFFORT needs thinking on (it sets the effort of thinking)."""
    if thinking not in THINKING:
        raise Refused(f"AIDER_THINKING must be on or off, not '{thinking}'")
    if _TOKENS.fullmatch(max_tokens) is None:
        raise Refused("AIDER_MAX_TOKENS must be a number of tokens")
    if effort and thinking != "on":
        raise Refused("AIDER_EFFORT sets the effort of thinking: it needs AIDER_THINKING=on")


def model_settings(
    aider: AiderSettings | None,
    model: str,
    served: str,
    *,
    thinking: str,
    effort: str,
    max_tokens: str,
    edit_format: str,
    where: str,
) -> str:
    """The YAML model_settings writes for `openai/<served>`, from the model's `aider` table (None: the oracle's `no
    Aider sampling settings for '<model>': add them to <where>`, where the oracle says `model_settings in $0`); an
    effort the template does not take is refused with the table's own message. check_run_settings has passed."""
    if aider is None:
        raise Refused(f"no Aider sampling settings for '{model}': add them to {where}")
    body = [f"{name}: {value}" for name, value in aider.extra_body.items()]
    kwargs = [f"enable_thinking: {THINKING[thinking]}"] if aider.enable_thinking else []
    if thinking == "off" and aider.thinking_off_effort is not None:
        kwargs = [f'reasoning_effort: "{aider.thinking_off_effort}"']
    elif effort in aider.efforts:
        kwargs.append(f'reasoning_effort: "{effort}"')
    elif aider.effort_number is not None and re.fullmatch(aider.effort_number, effort):
        kwargs.append(f"reasoning_effort: {effort}")
    elif effort:
        raise Refused(aider.effort_message.replace("{effort}", effort))
    text = (
        f"- name: openai/{served}\n  edit_format: {edit_format}\n  use_repo_map: true\n"
        f"  use_temperature: {aider.temperature}\n  reasoning_tag: think\n"
        f"  extra_params:\n    max_tokens: {max_tokens}\n    timeout: 3600\n"
    )
    if aider.top_p is not None:
        text += f"    top_p: {aider.top_p}\n"
    if body or kwargs:
        text += "    extra_body:\n" + "".join(f"      {line}\n" for line in body)
        if kwargs:
            text += "      chat_template_kwargs:\n" + "".join(f"        {line}\n" for line in kwargs)
    return text
