class ExperienceBuffer:

    def __init__(self):

        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.log_probabilities = []
        self.values = []

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        log_probability,
        value
    ):

        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)

        self.log_probabilities.append(
            log_probability
        )

        self.values.append(value)

    def get_all(self):

        return {
            "states": self.states,
            "actions": self.actions,
            "rewards": self.rewards,
            "next_states": self.next_states,
            "dones": self.dones,
            "log_probabilities": self.log_probabilities,
            "values": self.values
        }

    def clear(self):

        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states.clear()
        self.dones.clear()
        self.log_probabilities.clear()
        self.values.clear()

    def __len__(self):

        return len(self.states)

    def is_empty(self):

        return len(self.states) == 0