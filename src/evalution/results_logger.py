import os
import csv
from datetime import datetime


class ResultsLogger:

    def __init__(self, output_dir="outputs/evaluation"):

        self.output_dir = output_dir

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

    def save_results(self, results, filename=None):

        if filename is None:

            filename = (
                f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            )

        filepath = os.path.join(
            self.output_dir,
            filename
        )

        if not results:
            raise ValueError("No evaluation results to save.")

        fieldnames = list(results[0].keys())

        with open(
            filepath,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(results)

        return filepath