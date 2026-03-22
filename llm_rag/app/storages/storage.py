from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import SystemMessage, BaseMessage


class MemoryWithSystemPrepend(BaseChatMessageHistory):
    def __init__(self, system_prompt: str):
        self.system_prompt = system_prompt
        self._messages = []  # Храним только диалог (без system)

    @property
    def messages(self):
        """При запросе истории добавляем system в начало"""
        return [SystemMessage(content=self.system_prompt)] + self._messages

    def add_message(self, message: BaseMessage):
        if not isinstance(message, SystemMessage):
            self._messages.append(message)  # добавляем сообщения только в диалог

    def clear(self):
        self._messages = []