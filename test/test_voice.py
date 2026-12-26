import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes import voice


class VoiceLanguageTests(unittest.IsolatedAsyncioTestCase):
    async def transcribe(self, language, text):
        reader = AsyncMock()
        reader.info = SimpleNamespace(mime_type="audio/webm;codecs=opus", size=4)
        reader.__aiter__.return_value = [b"clip"]
        with patch.object(voice, "AsyncGroq") as client:
            create = AsyncMock(return_value=SimpleNamespace(text=text))
            client.return_value.__aenter__.return_value.audio.transcriptions.create = create
            result = await voice._transcribe_clip(reader, language)
        return result, create.await_args.kwargs

    async def test_sinhala_allows_english_product_names_and_prices(self):
        text = "රු. 5,000ට අඩු Chocolate Cake තියෙනවද?"
        result, options = await self.transcribe("si", text)
        self.assertEqual(options["language"], "si")
        self.assertIn("කප්රුක", options["prompt"])
        self.assertEqual(result, {"text": text})

    async def test_sinhala_rejects_unexpected_scripts_before_inserting_text(self):
        for text in ("மலர்கள்", "꽃", "මට 꽃 ඕනේ"):
            with self.subTest(text=text):
                result, _ = await self.transcribe("si", text)
                self.assertIn("error", result)
                self.assertNotIn("text", result)

    async def test_english_and_auto_do_not_use_sinhala_prompt(self):
        result, options = await self.transcribe("en", "Show me flowers")
        self.assertEqual(options["language"], "en")
        self.assertNotIn("prompt", options)
        self.assertEqual(result, {"text": "Show me flowers"})

        result, options = await self.transcribe("auto", "மலர்கள்")
        self.assertNotIn("language", options)
        self.assertNotIn("prompt", options)
        self.assertEqual(result, {"text": "மலர்கள்"})

    def test_session_rejects_invalid_language_before_opening_room(self):
        app = FastAPI()
        app.include_router(voice.router)
        with TestClient(app) as client:
            response = client.post("/session?language=invalid")
        self.assertEqual(response.status_code, 422)
