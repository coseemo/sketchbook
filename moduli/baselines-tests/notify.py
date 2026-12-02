#notifiche opzionali a fine run o in caso di errore
#i segreti si passano come variabili d'ambiente, non nel file yaml:
#  NTFY_TOPIC                            notifiche push sul telefono con l'app ntfy (https://ntfy.sh)
#  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID  messaggio su telegram
#  WEBHOOK_URL                           slack, discord o qualsiasi webhook che accetti json
import os

import requests


def notify(ctx, title, message, logger=None):

    if not ctx.config.get("notifications", {}).get("enabled", False):
        return

    sent = []

    #una notifica che fallisce non deve mai interrompere un esperimento
    try:
        topic = os.environ.get("NTFY_TOPIC")

        if topic:
            requests.post(
                f"https://ntfy.sh/{topic}",
                data=message.encode("utf-8"),
                headers={"Title": title.encode("ascii", "ignore").decode()},
                timeout=10
            )
            sent.append("ntfy")

    except Exception as error:
        if logger:
            logger.warning(f"Notifica ntfy non inviata: {error}")

    try:
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat_id = os.environ.get("TELEGRAM_CHAT_ID")

        if token and chat_id:
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": f"{title}\n{message}"},
                timeout=10
            )
            sent.append("telegram")

    except Exception as error:
        if logger:
            logger.warning(f"Notifica telegram non inviata: {error}")

    try:
        webhook = os.environ.get("WEBHOOK_URL")

        if webhook:
            #slack usa "text", discord usa "content"
            requests.post(
                webhook,
                json={"text": f"{title}\n{message}", "content": f"{title}\n{message}"},
                timeout=10
            )
            sent.append("webhook")

    except Exception as error:
        if logger:
            logger.warning(f"Notifica webhook non inviata: {error}")

    if logger and sent:
        logger.info(f"Notifica inviata: {', '.join(sent)}")
