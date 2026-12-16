class FeedbackManager:
    def __init__(self): self.history=[]
    def record(self,metrics):
        self.history.append(dict(metrics)); return len(self.history)
    def latest(self): return self.history[-1] if self.history else None
