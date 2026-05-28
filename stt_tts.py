"""
STT / TTS wrappers using Deepgram
Note: With Twilio ConversationRelay, STT+TTS are handled by Twilio itself
via its built-in providers. This module is kept for future direct SIP use
or if you switch away from ConversationRelay to a raw WebSocket pipeline.

For ConversationRelay mode (current default):
- Twilio does STT → sends text via "prompt" event to your WS
- You send text back via "text" token → Twilio does TTS
So no Deepgram calls are needed in the live call path.

Deepgram is used here for:
1. Post-call transcript cleanup / enhancement
2. Optional direct STT if you move to raw audio streaming
"""

import os
import logging

logger = logging.getLogger(__name__)


class DeepgramSTT:
    """
    Deepgram STT wrapper.
    In ConversationRelay mode, Twilio handles STT and sends transcribed
    text to your WebSocket as 'prompt' events. This class is a placeholder
    for direct audio pipeline upgrades.
    """
    def __init__(self):
        self.api_key = os.environ.get("DEEPGRAM_API_KEY", "")
        if not self.api_key:
            logger.warning("DEEPGRAM_API_KEY not set — STT in passthrough mode")

    async def transcribe_audio(self, audio_bytes: bytes, encoding: str = "mulaw", sample_rate: int = 8000) -> str:
        """
        Transcribe raw audio bytes using Deepgram Nova-2.
        Used if you switch to raw Twilio Media Streams (non-ConversationRelay).
        """
        if not self.api_key:
            return ""

        import httpx
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    "https://api.deepgram.com/v1/listen",
                    headers={
                        "Authorization": f"Token {self.api_key}",
                        "Content-Type": "audio/x-mulaw"
                    },
                    params={
                        "model": "nova-2",
                        "encoding": encoding,
                        "sample_rate": sample_rate,
                        "smart_format": "true",
                        "utterances": "true"
                    },
                    content=audio_bytes,
                    timeout=10.0
                )
                data = resp.json()
                transcript = data["results"]["channels"][0]["alternatives"][0]["transcript"]
                return transcript.strip()
        except Exception as e:
            logger.error(f"Deepgram STT error: {e}")
            return ""


class DeepgramTTS:
    """
    Deepgram Aura TTS wrapper.
    In ConversationRelay mode, you send text tokens to Twilio and
    Twilio synthesizes speech. This class is for direct audio pipeline use.
    """
    def __init__(self):
        self.api_key = os.environ.get("DEEPGRAM_API_KEY", "")
        self.voice   = os.environ.get("TTS_VOICE", "aura-asteria-en")   # Natural female voice

    async def synthesize(self, text: str) -> bytes:
        """
        Convert text to speech audio bytes using Deepgram Aura.
        Returns mulaw 8kHz audio suitable for Twilio.
        """
        if not self.api_key:
            logger.warning("DEEPGRAM_API_KEY not set — TTS unavailable")
            return b""

        import httpx
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    "https://api.deepgram.com/v1/speak",
                    headers={
                        "Authorization": f"Token {self.api_key}",
                        "Content-Type": "application/json"
                    },
                    params={
                        "model": self.voice,
                        "encoding": "mulaw",
                        "sample_rate": 8000,
                        "container": "none"
                    },
                    json={"text": text},
                    timeout=15.0
                )
                return resp.content
        except Exception as e:
            logger.error(f"Deepgram TTS error: {e}")
            return b""


# Available Deepgram Aura voices (all free tier)
DEEPGRAM_VOICES = {
    "asteria":  "aura-asteria-en",    # Female, warm, professional
    "luna":     "aura-luna-en",       # Female, soft
    "stella":   "aura-stella-en",     # Female, bright
    "athena":   "aura-athena-en",     # Female, confident
    "hera":     "aura-hera-en",       # Female, authoritative
    "orion":    "aura-orion-en",      # Male, professional
    "arcas":    "aura-arcas-en",      # Male, warm
    "perseus":  "aura-perseus-en",    # Male, clear
    "angus":    "aura-angus-en",      # Male, Irish accent
    "orpheus":  "aura-orpheus-en",    # Male, deep
    "helios":   "aura-helios-en",     # Male, British
    "zeus":     "aura-zeus-en",       # Male, authoritative
}
