import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import gradio as gr
import httpx
import requests
from openai import APIConnectionError

from scraper import fetch_website_contents
from stream_brochure import stream_brochure


class BrochureTests(unittest.TestCase):
    """Exercise the Gradio callback without making website or API requests."""

    def setUp(self):
        self.client = MagicMock()

    def test_streams_accumulated_content_and_closes_stream(self):
        stream = self.client.chat.completions.create.return_value
        stream.__iter__.return_value = iter([
            SimpleNamespace(choices=[]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=" world"))]),
        ])
        with patch("stream_brochure.fetch_website_contents", return_value="Website") as fetch:
            result = list(stream_brochure(" Example ", " https://example.com ", self.client))

        self.assertEqual(result, ["", "Hello", "Hello world"])
        fetch.assert_called_once_with("https://example.com")
        messages = self.client.chat.completions.create.call_args.kwargs["messages"]
        self.assertIn("Example", messages[1]["content"])
        self.assertIn("Website", messages[1]["content"])
        stream.__exit__.assert_called_once()

    def test_invalid_inputs_are_reported_before_fetching(self):
        for name, url in [
            (" ", "https://example.com"),
            ("Example", "example.com"),
            ("Example", "https://[invalid"),
        ]:
            with self.subTest(name=name, url=url), patch("stream_brochure.fetch_website_contents") as fetch:
                with self.assertRaises(gr.Error):
                    list(stream_brochure(name, url, self.client))
                fetch.assert_not_called()

    def test_fetch_error_is_reported(self):
        with patch("stream_brochure.fetch_website_contents", side_effect=requests.Timeout):
            with self.assertRaisesRegex(gr.Error, "Could not fetch"):
                list(stream_brochure("Example", "https://example.com", self.client))
        self.client.chat.completions.create.assert_not_called()

    def test_api_error_is_reported(self):
        self.client.chat.completions.create.side_effect = APIConnectionError(
            request=httpx.Request("POST", "https://example.com")
        )
        with patch("stream_brochure.fetch_website_contents", return_value="Website"):
            with self.assertRaisesRegex(gr.Error, "OpenRouter"):
                list(stream_brochure("Example", "https://example.com", self.client))

    def test_empty_stream_is_reported(self):
        stream = self.client.chat.completions.create.return_value
        stream.__iter__.return_value = iter([SimpleNamespace(choices=[])])
        with patch("stream_brochure.fetch_website_contents", return_value="Website"):
            with self.assertRaisesRegex(gr.Error, "empty response"):
                list(stream_brochure("Example", "https://example.com", self.client))
        stream.__exit__.assert_called_once()

    def test_missing_api_key_is_reported_at_startup(self):
        with patch("stream_brochure.load_dotenv"), patch.dict("os.environ", {}, clear=True):
            from stream_brochure import main

            with self.assertRaisesRegex(RuntimeError, "OPENROUTER_API_KEY"):
                main()


class WebsiteContentsTests(unittest.TestCase):
    """Verify website fetch handling without contacting an external server."""

    @patch("scraper.requests.get")
    def test_fetch_checks_status_and_uses_timeout(self, get):
        response = get.return_value
        response.content = b"<title>Company</title><body>About us<script>hidden</script></body>"
        self.assertEqual(fetch_website_contents("https://example.com"), "Company\n\nAbout us")
        self.assertEqual(get.call_args.kwargs["timeout"], 15)
        response.raise_for_status.assert_called_once()

    @patch("scraper.requests.get")
    def test_http_failure_is_not_parsed(self, get):
        get.return_value.raise_for_status.side_effect = requests.HTTPError("Not found")
        with self.assertRaises(requests.HTTPError):
            fetch_website_contents("https://example.com")


if __name__ == "__main__":
    unittest.main()
