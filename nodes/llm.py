
import os
import requests

from crowd_sdk.tagme import TagmeClientAdvanced


ENDPOINTS = {
    "direct": "https://tagme.sberdevices.ru/ai/llm/v1/chat/completions",
    "aihf": "https://tagme.sberdevices.ru/x/aihf/llm/v1/chat/completions",
    "sigma": "https://tagme.sigma.sbrf.ru/ai/llm/v1/chat/completions",
    "device": "https://tagme.pd.sberdevices.ru/x/ai/llm/v1/chat/completions",
    "vsellm": "https://tagme.sberdevices.ru/x/ai/llm/v1/chat/completions",
}

CFG = {
    "direct": "~/configs/.ml_config.cfg",
    "aihf": "~/configs/.ml_config.cfg",
    "vsellm": "~/configs/.ml_config.cfg",
    "sigma": "~/configs/.ml_config_sigma.cfg",
    "device": "~/configs/.pd_sberdevices.cfg",
}

DEFAULT_MODEL = "GigaChat-4-708B-A41B"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_TOP_P = 1.0
MAX_TOKENS = 16000
TIMEOUT = (60, 180 * 4)


class GigaChatClient:

    def __init__(
        self,
        provider: str = "direct",
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        enable_web_search: bool = False,
    ):
        if provider not in ENDPOINTS:
            raise ValueError(
                f"Неизвестный provider: {provider}. "
                f"Допустимые значения: {list(ENDPOINTS)}"
            )

        self.provider = provider
        self.url = ENDPOINTS[provider]
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.enable_web_search = enable_web_search

        self.token = self._get_token()
        self.session = requests.Session()

    def _get_token(self) -> str:
        cfg_path = os.path.expanduser(CFG[self.provider])
        client = TagmeClientAdvanced(cfg_path)

        return client.client.token

    @staticmethod
    def _extract_content(data: dict) -> str:
        """
        Извлекает текст ответа из стандартного OpenAI-формата
        или формата aihf.
        """

        choices = data.get("choices") or []

        if not choices:
            raise ValueError(
                f"Модель вернула пустой choices: {data}"
            )

        choice = choices[0]

        # Формат aihf.
        if "messages" in choice:
            messages = choice.get("messages") or []

            if not messages:
                raise ValueError(
                    f"В ответе aihf отсутствует messages: {data}"
                )

            message = messages[0] or {}
            content = message.get("content", "")

        # Стандартный OpenAI-формат.
        else:
            message = choice.get("message") or {}
            content = message.get("content", "")

        if isinstance(content, list):
            content = " ".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Модель вернула пустой ответ. "
                f"Возможная причина — незавершённый вызов инструмента. "
                f"Ответ API: {data}"
            )

        return content

    def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Отправляет запрос модели.

        При enable_web_search=True подключает инструмент web_search.
        """

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": MAX_TOKENS,
        }

        if self.enable_web_search:
            payload["tools"] = [
                {
                    "type": "web_search"
                }
            ]

        # GigaChat direct и ift — отключаем проверку цензуры.
        if self.provider in ("direct", "ift"):
            payload["profanity_check"] = False

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

        response = self.session.post(
            self.url,
            headers=headers,
            json=payload,
            verify=False,
            timeout=TIMEOUT,
        )

        # Обновляем токен при истечении срока действия.
        if response.status_code == 401:
            self.token = self._get_token()
            headers["Authorization"] = (
                f"Bearer {self.token}"
            )

            response = self.session.post(
                self.url,
                headers=headers,
                json=payload,
                verify=False,
                timeout=TIMEOUT,
            )

        response.raise_for_status()

        data = response.json()

        return self._extract_content(data)
