#!/usr/bin/env python3
"""Run a two-agent debate and save the transcript in timestamped log files."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI


class Agent:
    """Debate agent with a fixed position and bounded memory."""

    def __init__(
        self,
        name: str,
        opinion: str,
        api_key: str,
        base_url: str,
        model: str,
        memory_size: int,
        debug: bool = False,
    ):
        self.name = name
        self.opinion = opinion
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.memory_size = memory_size
        self.debug = debug
        self.conversation_history: list[str] = []
        self.logger = logging.getLogger(f"Agent.{name}")

    def get_memory_context(self) -> str:
        if self.memory_size == 0:
            self.logger.debug("Memory disabled (memory_size=0)")
            return ""

        relevant_history = self.conversation_history[-self.memory_size :]
        context = "\n".join(relevant_history)
        self.logger.debug("Memory messages used: %s/%s", len(relevant_history), self.memory_size)
        return context

    def respond(self, topic: str, opponent_message: Optional[str] = None) -> str:
        if opponent_message is None:
            input_text = f"Debate topic: {topic}\n\nExplain your position."
            self.logger.info("Generating opening statement")
        else:
            memory_context = self.get_memory_context()
            context_part = f"Previous context:\n{memory_context}\n\n" if memory_context else ""
            input_text = f"{opponent_message}"
            self.logger.info("Responding to the opponent's previous message")

        try:
            client = OpenAI(api_key=self.api_key, base_url=self.base_url or None)
            messages = [
                {"role": "system", "content": self.opinion},
                {"role": "user", "content": input_text},
            ]

            response = client.chat.completions.create(model=self.model, messages=messages)
            content = response.choices[0].message.content
            agent_response = content.strip() if content else ""

            if opponent_message:
                self.conversation_history.append(f"Opponent: {opponent_message}")
            self.conversation_history.append(f"{self.name}: {agent_response}")

            self.logger.info("Response generated successfully: %s", agent_response)
            return agent_response
        except Exception as exc:
            error_message = f"API call failed for {self.name}: {exc}"
            print(error_message)
            self.logger.error(error_message)
            return f"[Error: {self.name} could not respond]"


def setup_logging(debug_level: str = "INFO") -> str:
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join("logs", f"debate_{timestamp}.log")

    handlers: list[logging.Handler] = [logging.FileHandler(log_file, encoding="utf-8")]
    if debug_level.upper() == "DEBUG":
        handlers.append(logging.StreamHandler())

    logging.basicConfig(
        level=getattr(logging, debug_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )
    return log_file


def main() -> None:
    load_dotenv(override=True)

    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    max_interactions = int(os.getenv("MAX_INTERACTIONS", "10"))
    memory_size = int(os.getenv("MEMORY_SIZE", "3"))
    topic = os.getenv("DEBATE_TOPIC", "Artificial intelligence should be regulated by government.")
    debug_level = os.getenv("DEBUG_LEVEL", "INFO")
    debug_terminal = os.getenv("DEBUG_TERMINAL", "false").lower() == "true"

    agent_a_opinion = os.getenv(
        "AGENT_A_OPINION",
        "I support strict government regulation of artificial intelligence.",
    )
    agent_b_opinion = os.getenv(
        "AGENT_B_OPINION",
        "I oppose strict government regulation of artificial intelligence.",
    )

    log_file = setup_logging(debug_level)
    logger = logging.getLogger("DebateMain")

    if not api_key or api_key == "your_api_key_here":
        print("Error: OPENAI_API_KEY is missing from the .env file")
        logger.error("OPENAI_API_KEY is missing from the .env file")
        return

    logger.info("=== STARTING DEBATE ===")
    logger.info("Configuration: model=%s, max_interactions=%s, memory_size=%s", model, max_interactions, memory_size)
    logger.info("Base URL: %s", base_url)
    logger.info("Topic: %s", topic)
    logger.info("Agent A opinion: %s", agent_a_opinion)
    logger.info("Agent B opinion: %s", agent_b_opinion)
    logger.info("Debug level: %s, terminal debug: %s", debug_level, debug_terminal)
    logger.info("Log file: %s", log_file)

    agent_a = Agent("Agent A", agent_a_opinion, api_key, base_url, model, memory_size, debug_terminal)
    agent_b = Agent("Agent B", agent_b_opinion, api_key, base_url, model, memory_size, debug_terminal)

    print("=" * 60)
    print("AI AGENT DEBATE")
    print("=" * 60)
    print(f"Topic: {topic}")
    print(f"Maximum interactions: {max_interactions}")
    print(f"Memory size: {memory_size} messages")
    print(f"Model: {model}")
    print(f"Debug level: {debug_level}")
    print(f"Log file: {log_file}")
    print("-" * 60)
    print(f"Agent A: {agent_a_opinion}")
    print(f"Agent B: {agent_b_opinion}")
    print("=" * 60)

    current_message = None

    for interaction in range(max_interactions):
        round_number = interaction + 1
        logger.info("--- ROUND %s ---", round_number)
        print(f"\n--- ROUND {round_number} ---")

        logger.info("%s turn", agent_a.name)
        print(f"\n{agent_a.name}:")
        response_a = agent_a.respond(topic, current_message)
        print(response_a)

        logger.info("%s turn", agent_b.name)
        print(f"\n{agent_b.name}:")
        response_b = agent_b.respond(topic, response_a)
        print(response_b)

        current_message = response_b
        print("\n" + "-" * 40)

    print("\n" + "=" * 60)
    print("DEBATE COMPLETED")
    print("=" * 60)
    print(f"Log saved to: {log_file}")

    logger.info("=== DEBATE COMPLETED ===")
    logger.info("Total rounds completed: %s", max_interactions)
    logger.info("Log file: %s", log_file)


if __name__ == "__main__":
    main()
