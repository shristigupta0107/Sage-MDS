class SupervisedExperiment:

    def __init__(self, model=None):

        self.model = model

    def set_model(self, model):

        self.model = model

    def train(self, train_data, validation_data=None):

        if self.model is None:

            raise ValueError(
                "Supervised model has not been configured."
            )

        if not hasattr(self.model, "fit"):

            raise TypeError(
                "Model must implement a fit() method."
            )

        if validation_data is not None:

            return self.model.fit(
                train_data,
                validation_data=validation_data
            )

        return self.model.fit(train_data)

    def generate(self, documents):

        if self.model is None:

            raise ValueError(
                "Supervised model has not been configured."
            )

        if not hasattr(self.model, "generate"):

            raise TypeError(
                "Model must implement a generate() method."
            )

        return self.model.generate(documents)

    def evaluate(self, dataset):

        if self.model is None:

            raise ValueError(
                "Supervised model has not been configured."
            )

        outputs = []

        for sample in dataset:

            summary = self.generate(
                sample["documents"]
            )

            outputs.append({
                "id": sample.get("id"),
                "generated_summary": summary,
                "reference_summary": sample.get(
                    "reference_summary", ""
                )
            })

        return outputs

if __name__ == "__main__":

    experiment = SupervisedExperiment()

    print(
        "Supervised experiment initialized. "
        "Attach a compatible model before training."
    )