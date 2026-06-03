#!/usr/bin/env python3
"""Run a multi-round debate among three AI agents."""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI


AGENT_DELIMITER = "--- AGENT_SEP ---"


def load_configuration() -> dict:
    env_file = sys.argv[1] if len(sys.argv) > 1 else ".env"
    load_dotenv(env_file)
    print(f"[INFO] Loaded configuration from: {env_file}")

    return {
        "api_key": os.getenv("API_KEY", ""),
        "api_endpoint": os.getenv("API_ENDPOINT", ""),
        "model": os.getenv("API_MODEL", "gpt-4o-mini"),
        "num_rounds": int(os.getenv("NUM_ROUNDS", "3")),
        "context_history": int(os.getenv("CONTEXT_HISTORY", "2")),
        "max_tokens": int(os.getenv("MAX_TOKENS", "1000")),
    }


CONFIG = load_configuration()
CLIENT = OpenAI(
    api_key=CONFIG["api_key"],
    base_url=CONFIG["api_endpoint"] or None,
)

AGENTS = [
    {
        "name": os.getenv("AGENT_1_NAME", "Agent A"),
        "opinion": os.getenv("AGENT_1_OPINION", "Initial opinion A."),
    },
    {
        "name": os.getenv("AGENT_2_NAME", "Agent B"),
        "opinion": os.getenv("AGENT_2_OPINION", "Initial opinion B."),
    },
    {
        "name": os.getenv("AGENT_3_NAME", "Agent C"),
        "opinion": os.getenv("AGENT_3_OPINION", "Initial opinion C."),
    },
]


def setup_logging() -> tuple[logging.Logger, Path]:
    """Configure console and file logging."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path("logs").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    log_path = Path("logs") / f"debate_log_{timestamp}.log"
    output_path = Path("outputs") / f"debate_output_{timestamp}.txt"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(__name__), output_path


LOGGER, OUTPUT_FILE = setup_logging()


class DebateAgent:
    """AI agent with a fixed initial opinion."""

    def __init__(self, name: str, opinion: str):
        self.name = name
        self.opinion = opinion
        self.messages: list[str] = []
        LOGGER.info("Initialized %s", self.name)

    def build_system_prompt(self) -> str:
        return f"You are {self.name}. Your opinion is: {self.opinion}"

    def build_context(self, all_messages: dict[str, list[str]], current_round: int) -> str:
        if current_round == 0:
            return ""

        start_round = max(0, current_round - CONFIG["context_history"])
        context_lines = ["=== PREVIOUS CONTEXT ==="]

        for round_index in range(start_round, current_round):
            context_lines.append(f"\n--- Round {round_index + 1} ---")
            for agent_config in AGENTS:
                agent_name = agent_config["name"]
                if round_index < len(all_messages.get(agent_name, [])):
                    context_lines.append(f"{agent_name}: {all_messages[agent_name][round_index]}")

        context_lines.append("\n=== END CONTEXT ===")
        return "\n".join(context_lines)

    def get_response(self, user_message: str) -> Optional[str]:
        try:
            response = CLIENT.chat.completions.create(
                model=CONFIG["model"],
                messages=[
                    {"role": "system", "content": self.build_system_prompt()},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=CONFIG["max_tokens"],
            )
            content = response.choices[0].message.content
            return content.strip() if content else ""
        except Exception as exc:
            LOGGER.error("API request failed for %s: %s", self.name, exc)
            return None


def write_header(agents: list[DebateAgent]) -> None:
    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        file.write("=" * 80 + "\n")
        file.write("AI AGENT DEBATE\n")
        file.write("=" * 80 + "\n\n")
        file.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        file.write(
            f"Configuration: {CONFIG['num_rounds']} rounds, "
            f"context history: {CONFIG['context_history']} rounds\n"
        )
        file.write(f"Model: {CONFIG['model']}\n\n")

        for agent in agents:
            file.write(f"Agent: {agent.name}\n")
            file.write(f"Opinion: {agent.opinion}\n\n")

        file.write("=" * 80 + "\n\n")


def append_agent_response(agent_name: str, response: str) -> None:
    with OUTPUT_FILE.open("a", encoding="utf-8") as file:
        file.write(f"{agent_name}:\n")
        file.write(f"{response}\n\n")
        file.write(f"{AGENT_DELIMITER}\n\n")


def run_debate() -> None:
    LOGGER.info("=" * 80)
    LOGGER.info("STARTING DEBATE")
    LOGGER.info("Model: %s", CONFIG["model"])
    LOGGER.info("Rounds: %s", CONFIG["num_rounds"])
    LOGGER.info("Agents: %s", ", ".join(agent["name"] for agent in AGENTS))
    LOGGER.info("=" * 80)

    agents = [DebateAgent(agent["name"], agent["opinion"]) for agent in AGENTS]
    all_messages = {agent.name: [] for agent in agents}
    write_header(agents)

    for round_index in range(CONFIG["num_rounds"]):
        round_number = round_index + 1
        LOGGER.info("ROUND %s", round_number)

        with OUTPUT_FILE.open("a", encoding="utf-8") as file:
            file.write(f"\n{'=' * 80}\n")
            file.write(f"ROUND {round_number}\n")
            file.write(f"{'=' * 80}\n\n")

        for agent in agents:
            LOGGER.info("%s is preparing a response", agent.name)
            user_message = (
                "Explain your position."
                if round_index == 0
                else agent.build_context(all_messages, round_index)
            )
            response = agent.get_response(user_message)

            if response:
                agent.messages.append(response)
                all_messages[agent.name].append(response)
                append_agent_response(agent.name, response)
                LOGGER.info("%s response saved", agent.name)
            else:
                fallback = f"[ERROR - Unable to obtain a response from {agent.name}]"
                append_agent_response(agent.name, fallback)
                LOGGER.error(fallback)

    with OUTPUT_FILE.open("a", encoding="utf-8") as file:
        file.write("=" * 80 + "\n")
        file.write("DEBATE COMPLETED\n")
        file.write("=" * 80 + "\n")

    LOGGER.info("Debate completed. Output saved to: %s", OUTPUT_FILE)


if __name__ == "__main__":
    if not CONFIG["api_key"] or CONFIG["api_key"] == "your-api-key-here":
        LOGGER.error("API_KEY is not configured in the .env file")
        print("[ERROR] API_KEY is not configured in the .env file")
        sys.exit(1)

    try:
        run_debate()
        print("\n[OK] Debate completed")
        print(f"Output saved to: {OUTPUT_FILE}")
    except Exception as exc:
        LOGGER.critical("Unexpected error: %s", exc, exc_info=True)
        print(f"\n[CRITICAL ERROR] {exc}")
        sys.exit(1)
