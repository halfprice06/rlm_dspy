"""
Simple Recursive Language Model (RLM) with REPL environment.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from rlm import RLM
from rlm.repl import REPLEnv
from rlm.utils.clients import create_llm_client, LLMClient
from rlm.utils.prompts import DEFAULT_QUERY, next_action_prompt, build_system_prompt
from rlm.utils.utils import (
    check_for_final_answer,
    convert_context_for_repl,
    process_code_execution,
    find_code_blocks,
)

from rlm.logger.root_logger import ColorfulLogger
from rlm.logger.repl_logger import REPLEnvLogger


# Validator callable used to normalize or validate structured outputs.
ValidatorFn = Callable[[Any], Any]


@dataclass
class RLMResult:
    """Container for the RLM completion outcome."""

    final_text: Optional[str] = None
    final_var_name: Optional[str] = None
    final_var_value: Optional[Any] = None
    raw_response: Optional[str] = None


class RLM_REPL(RLM):
    """RLM implementation that orchestrates a REPL loop with optional type guarantees."""
    
    def __init__(self, 
                 api_key: Optional[str] = None,
                 model: str = "gpt-5",
                 recursive_model: str = "gpt-5",
                 provider: str = "openai",
                 recursive_provider: Optional[str] = None,
                 max_iterations: int = 20,
                 depth: int = 0,
                 enable_logging: bool = False,
                 result_validator: Optional[ValidatorFn] = None,
                 expected_type: Optional[type] = None,
                 **llm_kwargs: Any,
                 ):
        self.api_key = api_key
        self.model = model
        self.recursive_model = recursive_model
        self.provider = provider
        self.recursive_provider = recursive_provider or provider
        self.llm_kwargs = llm_kwargs
        self.llm: LLMClient = create_llm_client(
            provider=provider,
            model=model,
            api_key=api_key,
            **llm_kwargs,
        )
        
        # Track recursive call depth to prevent infinite loops
        self.repl_env = None
        self.depth = depth # Unused in this version.
        self._max_iterations = max_iterations
        
        # Initialize colorful logger
        self.logger = ColorfulLogger(enabled=enable_logging)
        self.repl_env_logger = REPLEnvLogger(enabled=enable_logging)
        
        self.messages = []  # Initialize messages list
        self.query = None
        self.result_validator = result_validator
        self.expected_type = expected_type
        self.schema_prompt: Optional[str] = None
        self.schema_failure_prompt: Optional[str] = None
        self.schema_setup_code: Optional[str] = None
    
    def setup_context(
        self,
        context: List[str] | str | List[Dict[str, str]],
        query: Optional[str] = None,
        initial_locals: Optional[dict[str, Any]] = None,
    ):
        """
        Setup the context for the RLMClient.

        Args:
            context: The large context to analyze in the form of a list of messages, string, or Dict
            query: The user's question
        """
        if query is None:
            query = DEFAULT_QUERY

        self.query = query
        self.logger.log_query_start(query)

        # Initialize the conversation with the REPL prompt
        self.messages = build_system_prompt()

        if self.schema_prompt:
            self.messages.append({"role": "system", "content": self.schema_prompt})

        self.logger.log_initial_messages(self.messages)

        # Initialize REPL environment with context data
        context_data, context_str = convert_context_for_repl(context)

        self.repl_env = REPLEnv(
            context_json=context_data,
            context_str=context_str,
            recursive_model=self.recursive_model,
            recursive_provider=self.recursive_provider,
            llm_kwargs=self.llm_kwargs,
            setup_code=self.schema_setup_code,
            initial_locals=initial_locals,
        )
        
        return self.messages

    def completion(
        self,
        context: List[str] | str | List[Dict[str, str]],
        query: Optional[str] = None,
        initial_locals: Optional[dict[str, Any]] = None,
        input_aliases: Optional[list[str]] = None,
    ) -> RLMResult:
        """
        Given a query and a (potentially long) context, recursively call the LM
        to explore the context and provide an answer using a REPL environment.
        """
        self.messages = self.setup_context(context, query, initial_locals)

        result = RLMResult()
        if input_aliases:
            self.logger.log_tool_execution(
                "INPUT_ALIAS",
                f"Available input variables: {', '.join(input_aliases)}",
            )
        
        # Main loop runs for fixed # of root LM iterations
        for iteration in range(self._max_iterations):
            
            # Query root LM to interact with REPL environment
            prompt = next_action_prompt(query, iteration)
            if input_aliases:
                prompt["content"] += "\n\nAvailable input variables:" + "\n".join(f"- {alias}" for alias in input_aliases)

            response = self.llm.completion(self.messages + [prompt])
            
            # Check for code blocks
            code_blocks = find_code_blocks(response)
            self.logger.log_model_response(
                response, has_tool_calls=code_blocks is not None
            )
            
            # Process code execution or add assistant message
            if code_blocks is not None:
                self.messages = process_code_execution(
                    response,
                    self.messages,
                    self.repl_env,
                    self.repl_env_logger,
                    self.logger,
                )
            else:
                # Add assistant message when there are no code blocks
                assistant_message = {
                    "role": "assistant",
                    "content": "You responded with:\n" + response,
                }
                self.messages.append(assistant_message)
            
            # Check that model produced a final answer
            match = check_for_final_answer(
                response, self.repl_env, self.logger,
            )

            if match:
                (
                    answer_type,
                    content,
                    variable_name,
                    variable_value,
                ) = match

                if answer_type == 'FINAL':
                    result.final_text = content
                    result.raw_response = response
                    self.logger.log_final_response(content)
                    return result

                if answer_type == 'FINAL_VAR':
                    if variable_value is None:
                        self._handle_schema_failure(
                            "FINAL_VAR referenced `result` but the variable was missing or empty."
                        )
                        continue

                    if self.expected_type and not isinstance(
                        variable_value, self.expected_type
                    ):
                        mismatch_msg = (
                            "Structured output type mismatch: "
                            f"expected {self.expected_type}, "
                            f"got {type(variable_value)}"
                        )
                        self.logger.log_tool_execution("FINAL_VAR", mismatch_msg)
                        self._handle_schema_failure(mismatch_msg, initial_locals, input_aliases)
                        continue

                    if self.result_validator:
                        try:
                            variable_value = self.result_validator(variable_value)
                        except Exception as exc:
                            error_details = f"Validator rejected FINAL_VAR value: {exc}"
                            self.logger.log_tool_execution(
                                "FINAL_VAR",
                                error_details,
                            )
                            self._handle_schema_failure(str(exc), initial_locals, input_aliases)
                            continue

                    result.final_var_name = variable_name
                    result.final_var_value = variable_value
                    result.raw_response = response

                    # Provide a string representation for compatibility.
                    try:
                        result.final_text = str(variable_value)
                    except Exception:  # pragma: no cover - extremely rare
                        result.final_text = repr(variable_value)
                    self.logger.log_final_response(result.final_text)
                    return result

            
        # If we reach here, no final answer was found in any iteration
        print("No final answer found in any iteration")
        self.messages.append(next_action_prompt(query, iteration, final_answer=True))
        final_answer = self.llm.completion(self.messages)
        self.logger.log_final_response(final_answer)

        result.final_text = final_answer
        result.raw_response = final_answer
        return result

    def set_schema(
        self,
        prompt: Optional[str] = None,
        failure_prompt: Optional[str] = None,
        setup_code: Optional[str] = None,
        expected_type: Optional[type] = None,
        validator: Optional[ValidatorFn] = None,
    ) -> None:
        """Configure schema guidance and validation for the next completion."""

        self.schema_prompt = prompt
        self.schema_failure_prompt = failure_prompt
        self.schema_setup_code = setup_code
        self.expected_type = expected_type
        self.result_validator = validator

    def _handle_schema_failure(
        self,
        error_message: str,
        initial_locals: Optional[dict[str, Any]] = None,
        input_aliases: Optional[list[str]] = None,
    ) -> None:
        """Inject feedback into the conversation when validation fails."""

        prompt = self.schema_failure_prompt or (
            "The previous FINAL_VAR value was invalid: {error}. "
            "Revisit the required schema and rebuild the `result` dict before returning FINAL_VAR(\"result\")."
        )

        message = prompt.format(error=error_message, schema=self.schema_prompt or "")
        if input_aliases:
            message += "\n\nRemember, these input variables are available: " + ", ".join(input_aliases)
        self.messages.append({"role": "user", "content": message})

        if initial_locals:
            self.repl_env.locals.update(initial_locals)
    
    def cost_summary(self) -> Dict[str, Any]:
        """Get the cost summary of the Root LM + Sub-RLM Calls."""
        raise NotImplementedError("Cost tracking not implemented for RLM REPL.")

    def reset(self):
        """Reset the (REPL) environment and message history."""
        self.repl_env = REPLEnv()
        self.messages = []
        self.query = None


if __name__ == "__main__":
    pass
