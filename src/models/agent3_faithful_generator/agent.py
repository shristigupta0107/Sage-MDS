from .bart_model import BARTSummarizer
from .pegasus_model import PEGASUSSummarizer
from .decoder import SummaryDecoder
from .self_healing import SelfHealingGenerator

class FaithfulGeneratorAgent:

    def __init__(
        self,
        model_type="bart",
        model_name=None,
        max_input_length=1024,
        max_output_length=180,
        min_output_length=30,
        num_beams=4,
        device=None
    ):

        self.model_type = model_type.lower()

        self.max_input_length = max_input_length
        self.max_output_length = max_output_length

        if self.model_type == "bart":

            model_name = model_name or "facebook/bart-large-cnn"

            self.generator = BARTSummarizer(
                model_name=model_name,
                max_input_length=max_input_length,
                max_output_length=max_output_length,
                min_output_length=min_output_length,
                num_beams=num_beams,
                device=device
            )

        elif self.model_type == "pegasus":

            model_name = (
                model_name or "google/pegasus-cnn_dailymail"
            )

            self.generator = PEGASUSSummarizer(
                model_name=model_name,
                max_input_length=max_input_length,
                max_output_length=max_output_length,
                min_output_length=min_output_length,
                num_beams=num_beams,
                device=device
            )

        else:

            raise ValueError(
                "model_type must be 'bart' or 'pegasus'."
            )

        self.decoder = SummaryDecoder(
            min_words=10,
            max_words=max_output_length * 2
        )

        self.self_healing = SelfHealingGenerator(
            max_retries=2,
            min_words=10,
            max_words=max_output_length * 2
        )

    def prepare_input(self, context):

        if isinstance(context, str):

            text = context

        elif isinstance(context, list):

            text = " ".join(
                str(item) for item in context
            )

        elif isinstance(context, dict):

            text = context.get(
                "unified_context",
                context.get("summary_context", "")
            )

        else:

            raise TypeError(
                "Context must be a string, list or dictionary."
            )

        text = text.strip()

        if not text:

            raise ValueError(
                "Aggregated context cannot be empty."
            )

        return text

    def generate_summary(self, context):

        input_text = self.prepare_input(context)

        recovery_result = (
            self.self_healing.generate_with_recovery(
                self.generator,
                input_text
            )
        )

        summary = recovery_result["summary"]

        if not summary:

            raise RuntimeError(
                "Summary generation failed: "
                + recovery_result["status"]
            )

        validation = self.decoder.validate(summary)

        return {
            "summary": summary,
            "model": self.model_type,
            "validation": validation,
            "self_healing": recovery_result
        }

    def generate(self, context):

        result = self.generate_summary(context)

        return result["summary"]

if __name__ == "__main__":

    # Model initialization may download pretrained weights.
    agent = FaithfulGeneratorAgent(
        model_type="bart"
    )

    sample_context = (
        "Artificial intelligence is being used in healthcare. "
        "Machine learning helps doctors analyze medical images. "
        "AI systems can support disease detection and diagnosis."
    )

    result = agent.generate_summary(sample_context)

    print("\nGenerated Summary:")
    print(result["summary"])

    print("\nValidation:")
    print(result["validation"])

    print("\nRecovery Information:")
    print(result["self_healing"])