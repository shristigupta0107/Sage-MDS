from datetime import datetime
from collections import defaultdict


class AgentCommunication:

    def __init__(self):

        self.messages = defaultdict(list)
        self.communication_history = []

    def send_message(
        self,
        sender,
        receiver,
        message_type,
        payload
    ):

        if not sender or not receiver:
            raise ValueError(
                "Sender and receiver are required."
            )

        message = {
            "sender": sender,
            "receiver": receiver,
            "message_type": message_type,
            "payload": payload,
            "timestamp": datetime.now().isoformat()
        }

        self.messages[receiver].append(message)

        self.communication_history.append(message)

        return message

    def receive_messages(self, receiver):

        received = self.messages[receiver].copy()

        self.messages[receiver].clear()

        return received

    def broadcast(self, sender, receivers, message_type, payload):

        results = []

        for receiver in receivers:

            message = self.send_message(
                sender=sender,
                receiver=receiver,
                message_type=message_type,
                payload=payload
            )

            results.append(message)

        return results

    def get_history(self):

        return list(self.communication_history)

    def clear_history(self):

        self.messages.clear()

        self.communication_history.clear()