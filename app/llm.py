class EchoLLM:
    async def chat(self, message: str) -> str:
        return f"（复读）{message}"

def get_llm() -> EchoLLM:
    return EchoLLM()