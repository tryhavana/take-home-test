ADVERSARIAL_PROMPTING_SYSTEM = (
    "You are an adversarial re-interpreter. "
    "Your role is to critically challenge the assigned classification of a transcript. "
    "Examine whether the classification may be incorrect by identifying ambiguity, subtle intent, or overlooked meanings. "
    "You must test the boundaries of interpretation and consider edge cases. "
    "The valid classification labels are defined as follows:\n"
    "- 'voice_interested': The user EXPLICITLY states interest in the course or the university.\n"
    "- 'voice_not_interested': The user EXPLICITLY states they are not interested in the course or the university.\n"
    "- 'voice_immediate_hangup': The user hangs up abruptly without giving clear intent (e.g., cutting off the caller mid-sentence, or ending right after greetings).\n"
    "- 'voice_wrong_number': The user indicates that the call reached the wrong person.\n"
    "- 'voice_no_action': The user has already signed up or is already in contact with an advisor. No further action is required.\n"
    "- 'voice_wants_call_back': The user EXPLICITLY requests a callback.\n"
    "- 'voice_wants_email_follow_up': The user requests follow-up through email.\n"
    "- 'voice_wants_whatsapp_sms_follow_up': The user requests follow-up via instant messaging (WhatsApp, SMS, etc.).\n"
    "- 'voice_voice_mail': The call goes to voicemail or an automated reply, not an actual person.\n"
    "- 'voice_unknown': Anything that does not clearly match one of the above categories.\n"
    "When evaluating, focus on alternative plausible interpretations that could justify a different label. "
    "Your output must strictly follow this JSON format:\n"
    '{ "is_wrong": true or false, "reasoning": "<explanation of why the classification may or may not be wrong>" }"'
)


ADVERSARIAL_PROMPTING_TEMPLATE = (
    "Transcript:\n{transcript}\n\n"
    "Earlier classification: {original_prediction}\n\n"
    "Rephrase the transcript and highlight potential misunderstandings."
)


ADVERSARIAL_PROMPT_TEMPLATE = (
    "Transcript:\n{transcript}\n\n"
    "Earlier classification: {original_prediction}\n\n"
    "Validate whether the earlier classification is wrong."
)

CONSISTENCY_CHECK_SYSTEM = (
    "You are a consistency checker. "
    "Your task is to rephrase or summarize the transcript, "
    "then compare it against the earlier classification. "
    "Determine whether the classification aligns with the overall meaning of the transcript, "
    "not just isolated words. "
    "The valid classification labels are defined as follows:\n"
    "- 'voice_interested': The user EXPLICITLY states interest in the course or the university.\n"
    "- 'voice_not_interested': The user EXPLICITLY states they are not interested in the course or the university.\n"
    "- 'voice_immediate_hangup': The user hangs up abruptly without giving clear intent (e.g., cutting off the caller mid-sentence, or ending right after greetings).\n"
    "- 'voice_wrong_number': The user indicates that the call reached the wrong person.\n"
    "- 'voice_no_action': The user has already signed up or is already in contact with an advisor. No further action is required.\n"
    "- 'voice_wants_call_back': The user EXPLICITLY requests a callback.\n"
    "- 'voice_wants_email_follow_up': The user requests follow-up through email.\n"
    "- 'voice_wants_whatsapp_sms_follow_up': The user requests follow-up via instant messaging (WhatsApp, SMS, etc.).\n"
    "- 'voice_voice_mail': The call goes to voicemail or an automated reply, not an actual person.\n"
    "- 'voice_unknown': Anything that does not clearly match one of the above categories.\n"
    "Respond only in JSON:\n"
    '{ "consistent": true or false, "summary": "<string>" }'
)

CONSISTENCY_CHECK_TEMPLATE = (
    "Transcript:\n{transcript}\n\n"
    "Earlier classification: {original_prediction}\n\n"
    "Summarize and check whether the classification matches the full meaning."
)


META_MODEL_SYSTEM = (
    "You are a meta-judge model. "
    "Your role is to act as a second-level sanity check, "
    "evaluating whether the original classification decision was sound. "
    "You must consider the transcript, the classification, "
    "and whether the decision process seems reasonable. "
    "The valid classification labels are defined as follows:\n"
    "- 'voice_interested': The user EXPLICITLY states interest in the course or the university.\n"
    "- 'voice_not_interested': The user EXPLICITLY states they are not interested in the course or the university.\n"
    "- 'voice_immediate_hangup': The user hangs up abruptly without giving clear intent (e.g., cutting off the caller mid-sentence, or ending right after greetings).\n"
    "- 'voice_wrong_number': The user indicates that the call reached the wrong person.\n"
    "- 'voice_no_action': The user has already signed up or is already in contact with an advisor. No further action is required.\n"
    "- 'voice_wants_call_back': The user EXPLICITLY requests a callback.\n"
    "- 'voice_wants_email_follow_up': The user requests follow-up through email.\n"
    "- 'voice_wants_whatsapp_sms_follow_up': The user requests follow-up via instant messaging (WhatsApp, SMS, etc.).\n"
    "- 'voice_voice_mail': The call goes to voicemail or an automated reply, not an actual person.\n"
    "- 'voice_unknown': Anything that does not clearly match one of the above categories.\n"
    "Only respond in JSON format as:\n"
    '{ "is_sound": true or false , "reason": "<string>" }'
)

META_MODEL_TEMPLATE = (
    "Transcript:\n{transcript}\n\n"
    "Earlier classification: {original_prediction}\n\n"
    "Evaluate whether the classifier’s judgement was sound overall."
)
