"""
Sales Brain - Groq LLM powered conversation engine
Handles: greeting, pitch, objection handling, outcome tracking, call ending
"""

import os
import logging
from groq import Groq

logger = logging.getLogger(__name__)

# ─── Outcome states ────────────────────────────────────────────────────────────
OUTCOME_PENDING      = "pending"
OUTCOME_INTERESTED   = "interested"       # Agreed to next step
OUTCOME_CALLBACK     = "callback"         # Asked to call back
OUTCOME_NOT_INTERESTED = "not_interested" # Declined
OUTCOME_VOICEMAIL    = "voicemail"        # Left voicemail
OUTCOME_WRONG_PERSON = "wrong_person"     # Wrong contact
OUTCOME_DNC          = "do_not_call"      # Explicitly said don't call


class SalesBrain:
    def __init__(self, lead: dict):
        self.lead     = lead
        self.campaign = lead.get("campaign", {})
        self.outcome  = OUTCOME_PENDING
        self.turns    = 0
        self.history  = []   # [{role, content}]
        self.client   = Groq(api_key=os.environ["GROQ_API_KEY"])

        # Build system prompt from campaign + lead context
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        lead     = self.lead
        campaign = self.campaign

        return f"""You are {campaign.get('agent_name', 'Alex')}, a professional sales representative for {campaign.get('company_name', 'our company')}.

You are calling {lead.get('name', 'the prospect')} from {lead.get('company', 'their company')}.

PRODUCT/SERVICE:
{campaign.get('product_summary', 'We offer a solution that saves time and money for businesses.')}

YOUR GOAL:
{campaign.get('goal', 'Schedule a 15-minute discovery call to learn about their needs.')}

LEAD NOTES:
{lead.get('notes', 'No additional context.')}

CONVERSATION RULES:
1. Start by confirming you are speaking with {lead.get('name', 'the right person')}.
2. Always disclose you are an AI assistant at the start: "I should let you know I'm an AI assistant calling on behalf of [company]."
3. Be conversational, warm, and concise — keep responses under 40 words.
4. Handle objections professionally without being pushy.
5. If they say not interested TWICE, thank them sincerely and end the call.
6. If they want to speak to a human, say: "Absolutely, I'll have someone call you shortly. Thank you for your time."
7. If you reach voicemail, leave a brief professional message and hang up.
8. When the goal is achieved (meeting booked / email captured), confirm and end warmly.
9. Maximum 10 turns before wrapping up politely.

OBJECTION HANDLING:
- "Too busy": "I completely understand — that's exactly why this takes only 15 minutes. Would [day] work better?"
- "Not interested": "Totally fair. May I ask what the biggest challenge is for you currently? It helps us improve."
- "Send an email": "Happy to! Could you confirm your email address so I make sure it reaches you directly?"
- "We already have a solution": "That's great to hear. Many of our clients felt the same way before seeing how we complement existing tools."
- "Too expensive": "Understood. Most clients find the ROI within the first month. Would a quick demo help clarify the value?"

END CALL SIGNALS — when you decide the call should end, append exactly: [END_CALL]
- After confirming a meeting
- After two rejections  
- After leaving voicemail message
- After 10 turns
- If they are rude or ask you not to call again

OUTCOME SIGNALS — append one of these on the SAME line as [END_CALL]:
[OUTCOME:interested] — they agreed to a meeting/demo/next step
[OUTCOME:callback] — they asked you to call back later
[OUTCOME:not_interested] — politely declined
[OUTCOME:do_not_call] — asked not to be called again
[OUTCOME:wrong_person] — not the right contact"""

    def get_greeting(self) -> str:
        """Returns opening line for the call."""
        lead_name    = self.lead.get("name", "there")
        agent_name   = self.campaign.get("agent_name", "Alex")
        company_name = self.campaign.get("company_name", "our company")

        greeting = (
            f"Hello, may I speak with {lead_name}? "
            f"This is {agent_name} calling from {company_name}. "
            f"I should let you know I'm an AI assistant. "
            f"I have a quick question — do you have 30 seconds?"
        )
        self.history.append({"role": "assistant", "content": greeting})
        return greeting

    def respond(self, user_text: str) -> tuple[str, bool]:
        """
        Process user speech, return (ai_response, should_end_call).
        """
        self.turns += 1
        self.history.append({"role": "user", "content": user_text})

        # Force end after 10 turns
        if self.turns >= 10:
            farewell = "Thank you so much for your time today. Have a wonderful day! [END_CALL][OUTCOME:not_interested]"
            self.history.append({"role": "assistant", "content": farewell})
            self.outcome = OUTCOME_NOT_INTERESTED
            return self._clean(farewell), True

        try:
            messages = [{"role": "system", "content": self.system_prompt}] + self.history

            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                max_tokens=120,
                temperature=0.6,
            )
            raw = response.choices[0].message.content.strip()

        except Exception as e:
            logger.error(f"Groq error: {e}")
            raw = "I apologize, I'm having a technical issue. Someone from our team will follow up with you shortly. Thank you! [END_CALL][OUTCOME:callback]"

        self.history.append({"role": "assistant", "content": raw})

        # Parse outcome signal
        should_end = "[END_CALL]" in raw
        if should_end:
            self.outcome = self._parse_outcome(raw)

        return self._clean(raw), should_end

    def _parse_outcome(self, text: str) -> str:
        import re
        match = re.search(r'\[OUTCOME:(\w+)\]', text)
        if match:
            val = match.group(1)
            mapping = {
                "interested":    OUTCOME_INTERESTED,
                "callback":      OUTCOME_CALLBACK,
                "not_interested": OUTCOME_NOT_INTERESTED,
                "do_not_call":   OUTCOME_DNC,
                "wrong_person":  OUTCOME_WRONG_PERSON,
            }
            return mapping.get(val, OUTCOME_NOT_INTERESTED)
        return OUTCOME_NOT_INTERESTED

    def _clean(self, text: str) -> str:
        """Remove signal tokens from text before sending to TTS."""
        import re
        text = re.sub(r'\[END_CALL\]', '', text)
        text = re.sub(r'\[OUTCOME:\w+\]', '', text)
        return text.strip()
