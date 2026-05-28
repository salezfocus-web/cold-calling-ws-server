"""
Cold Calling AI Agent - Railway WebSocket Server
Handles: Twilio webhook (/twiml), WebSocket bridge (/ws), call trigger (/trigger)
"""

import os
import json
import asyncio
import logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException
from fastapi.responses import Response
import httpx

from sales_brain import SalesBrain
from stt_tts import DeepgramSTT, DeepgramTTS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Cold Calling AI - WS Server")

# ─── In-memory call state ────────────────────────────────────────────────────
active_calls: dict[str, dict] = {}   # call_sid → { brain, transcript, status }


# ─── Health check ─────────────────────────────────────────────────────────────
@app.get("/")
async def health():
    return {"status": "online", "active_calls": len(active_calls)}


# ─── Twilio calls this when the outbound call is answered ─────────────────────
@app.post("/twiml")
async def twiml_handler(request: Request):
    """
    Returns TwiML that tells Twilio to open a ConversationRelay WebSocket
    back to this server for real-time audio streaming.
    """
    form = await request.form()
    call_sid = form.get("CallSid", "unknown")
    to_number = form.get("To", "")
    
    # Retrieve lead context stored when call was triggered
    lead_ctx = active_calls.get(call_sid, {}).get("lead", {})
    lead_name = lead_ctx.get("name", "there")

    host = os.environ.get("RAILWAY_PUBLIC_DOMAIN", request.headers.get("host", ""))
    ws_url = f"wss://{host}/ws/{call_sid}"

    logger.info(f"📞 Call answered | SID={call_sid} | Lead={lead_name} | WS={ws_url}")

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <ConversationRelay url="{ws_url}" welcomeGreeting="false" interruptByDtmf="false" />
  </Connect>
</Response>"""

    return Response(content=twiml, media_type="application/xml")


# ─── WebSocket: real-time audio bridge ────────────────────────────────────────
@app.websocket("/ws/{call_sid}")
async def websocket_bridge(websocket: WebSocket, call_sid: str):
    await websocket.accept()
    logger.info(f"🔌 WS connected | SID={call_sid}")

    # Retrieve stored lead context
    call_state = active_calls.get(call_sid, {})
    lead = call_state.get("lead", {})

    brain = SalesBrain(lead=lead)
    stt   = DeepgramSTT()
    tts   = DeepgramTTS()

    active_calls[call_sid] = {
        **call_state,
        "brain": brain,
        "transcript": [],
        "status": "connected"
    }

    # Send opening greeting
    greeting = brain.get_greeting()
    logger.info(f"🤖 Greeting: {greeting}")
    await send_tts(websocket, tts, greeting, call_sid)

    try:
        while True:
            raw = await websocket.receive_text()
            event = json.loads(raw)
            event_type = event.get("type", "")

            if event_type == "prompt":
                # ConversationRelay sends transcribed user speech as "prompt"
                user_text = event.get("voicePrompt", "").strip()
                if not user_text:
                    continue

                logger.info(f"👤 Lead [{call_sid}]: {user_text}")
                active_calls[call_sid]["transcript"].append({
                    "role": "lead", "text": user_text
                })

                # Get AI response
                ai_response, should_end = brain.respond(user_text)
                logger.info(f"🤖 Agent [{call_sid}]: {ai_response}")
                active_calls[call_sid]["transcript"].append({
                    "role": "agent", "text": ai_response
                })

                # Send AI response as speech
                await send_tts(websocket, tts, ai_response, call_sid)

                if should_end:
                    logger.info(f"📵 Ending call | SID={call_sid}")
                    await asyncio.sleep(1.5)
                    await websocket.send_text(json.dumps({"type": "end"}))
                    break

            elif event_type == "interrupt":
                logger.info(f"⚡ Interrupted | SID={call_sid}")

            elif event_type == "dtmf":
                digit = event.get("digit", "")
                logger.info(f"🔢 DTMF {digit} | SID={call_sid}")

            elif event_type == "stop":
                logger.info(f"🛑 Call stopped | SID={call_sid}")
                break

    except WebSocketDisconnect:
        logger.info(f"🔌 WS disconnected | SID={call_sid}")
    except Exception as e:
        logger.error(f"❌ WS error | SID={call_sid} | {e}")
    finally:
        # Save final transcript and outcome
        if call_sid in active_calls:
            active_calls[call_sid]["status"] = "completed"
            logger.info(f"✅ Call completed | SID={call_sid}")


async def send_tts(websocket: WebSocket, tts: "DeepgramTTS", text: str, call_sid: str):
    """Send text as TTS audio token to ConversationRelay."""
    try:
        await websocket.send_text(json.dumps({
            "type": "text",
            "token": text,
            "last": True
        }))
    except Exception as e:
        logger.error(f"TTS send error | SID={call_sid} | {e}")


# ─── Trigger outbound call (called from HF Space) ─────────────────────────────
@app.post("/trigger")
async def trigger_call(request: Request):
    """
    HF Space calls this endpoint to initiate an outbound call.
    Body: { lead: {...}, campaign: {...} }
    """
    data = await request.json()
    lead     = data.get("lead", {})
    campaign = data.get("campaign", {})

    to_number   = lead.get("phone", "")
    from_number = os.environ["TWILIO_PHONE_NUMBER"]
    account_sid = os.environ["TWILIO_ACCOUNT_SID"]
    auth_token  = os.environ["TWILIO_AUTH_TOKEN"]
    host        = os.environ.get("RAILWAY_PUBLIC_DOMAIN", "")

    if not to_number:
        raise HTTPException(status_code=400, detail="Missing phone number")

    twiml_url = f"https://{host}/twiml"

    # Create Twilio call via REST API
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Calls.json",
            auth=(account_sid, auth_token),
            data={
                "To":  to_number,
                "From": from_number,
                "Url": twiml_url,
                "Method": "POST",
                "StatusCallbackMethod": "POST",
                "MachineDetection": "Enable",         # Voicemail detection
                "MachineDetectionTimeout": "30",
            }
        )

    if resp.status_code not in (200, 201):
        logger.error(f"Twilio error: {resp.text}")
        raise HTTPException(status_code=500, detail=f"Twilio error: {resp.text}")

    call_data = resp.json()
    call_sid  = call_data.get("sid", "")

    # Pre-store lead + campaign context so /twiml and /ws can access it
    active_calls[call_sid] = {
        "lead": {**lead, "campaign": campaign},
        "status": "initiated",
        "transcript": []
    }

    logger.info(f"📲 Call initiated | SID={call_sid} | To={to_number}")
    return {"call_sid": call_sid, "status": "initiated"}


# ─── Get call status / transcript (polled by HF Space) ────────────────────────
@app.get("/call/{call_sid}")
async def get_call_status(call_sid: str):
    state = active_calls.get(call_sid)
    if not state:
        raise HTTPException(status_code=404, detail="Call not found")
    return {
        "call_sid":  call_sid,
        "status":    state.get("status"),
        "transcript": state.get("transcript", []),
        "outcome":   state.get("brain").outcome if state.get("brain") else None
    }


# ─── List all calls (polled by HF Space dashboard) ────────────────────────────
@app.get("/calls")
async def list_calls():
    return [
        {
            "call_sid": sid,
            "status":   s.get("status"),
            "lead":     s.get("lead", {}).get("name", "unknown"),
            "outcome":  s.get("brain").outcome if s.get("brain") else "pending"
        }
        for sid, s in active_calls.items()
    ]


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
