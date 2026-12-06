import json

import pytest

from app.agents import prompts
from app.llm.client import RawJSONOutputSchema
from app.schemas import CardDraft


def test_text_fallback_has_complete_schema_and_preserves_raw_response(monkeypatch):
    monkeypatch.setattr(prompts.settings, "llm_output_mode", "text")
    assert prompts.output_schema(CardDraft) is None
    text = prompts.generator_instructions()
    assert '"confidence"' in text
    assert '"SEOBlock"' in text
    assert '"SourceRef"' in text
    assert '"maxLength": 60' in text
    assert '"missing_fields"' in text


def test_schema_mode_sends_schema_but_defers_raw_output_validation(monkeypatch):
    monkeypatch.setattr(prompts.settings, "llm_output_mode", "json_schema")
    schema = prompts.output_schema(CardDraft)
    assert isinstance(schema, RawJSONOutputSchema)
    assert schema.json_schema() == CardDraft.model_json_schema()
    assert schema.validate_json("broken {") == "broken {"
    assert not schema.is_plain_text()
    assert json.loads(json.dumps(schema.json_schema()))["properties"]["confidence"]["maximum"] == 1


async def _run_fake_sdk_response(text, schema):
    from agents import Agent, Model, ModelResponse, RunConfig, Runner, Usage
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    class FakeModel(Model):
        async def get_response(self, *args, **kwargs):
            assert kwargs["output_schema"] is schema
            return ModelResponse(
                output=[
                    ResponseOutputMessage(
                        id="message-1",
                        type="message",
                        role="assistant",
                        status="completed",
                        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
                    )
                ],
                usage=Usage(),
                response_id="response-1",
            )

        async def stream_response(self, *args, **kwargs):
            raise AssertionError("streaming is not used")
            yield  # pragma: no cover

    result = await Runner.run(
        Agent(name="Raw", model=FakeModel(), output_type=schema),
        "test",
        run_config=RunConfig(tracing_disabled=True),
    )
    return result.final_output


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["text", "json_schema"])
async def test_sdk_retains_invalid_raw_text_for_service_repair(monkeypatch, mode):
    monkeypatch.setattr(prompts.settings, "llm_output_mode", mode)
    assert await _run_fake_sdk_response("broken {", prompts.output_schema(CardDraft)) == "broken {"
